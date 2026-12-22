"""Capture store (architecture §5.1-5.2; invariants 3, 4): hash-chained JSONL index + safetensors shards.

tap() is the hot path (detach+clone, timestamp, enqueue). Hashing, device->host, top-k and all I/O
happen on one writer thread. The top-k shadow is computed once per shard, batched: topk_fn takes the
shard's list of tensors and returns one shadow per tensor (F-8). A shard is durable (tmp, fsync, rename, dir fsync) before its index lines
are appended, so the index never points at a missing shard. close() appends a chained seal line.

CLI: python -m clearsynapse.capture verify <store_dir> <run_id>
"""
import hashlib, json, os, queue, re, sys, threading, time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

GENESIS = "0" * 64
HOP_KINDS = {"inner-step", "round-handoff", "agent-handoff"}
SPLITS = {"dev", "sealed", "public-test"}
CONTENT_CLASSES = {"synthetic", "public-benchmark"}  # non-synthetic is refused until encryption at rest (§8)
_RUN_ID = re.compile(r"^[A-Za-z0-9_-]+\Z")
_RETENTION = re.compile(r"^(synthetic|public-benchmark)-\d{1,4}d\Z")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _record_hash(rec: dict) -> str:
    body = {k: v for k, v in rec.items() if k != "record_sha256"}
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _tensor_hash(t: torch.Tensor) -> str:
    return hashlib.sha256(t.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()


def _fsync_dir(d: Path) -> None:
    fd = os.open(d, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _inside_git_tree(p: Path) -> bool:
    return any((q / ".git").exists() for q in [p, *p.parents])


class CaptureWriter:
    def __init__(self, store_dir, run_id, *, content_class, retention_class="synthetic-90d", model_id,
                 model_revision, adapter_id=None, adapter_sha256=None, topk_fn=None, shard_size=64):
        if content_class not in CONTENT_CLASSES:
            raise ValueError(f"capture refuses content_class={content_class!r}; allowed: {sorted(CONTENT_CLASSES)}")
        if not _RUN_ID.match(run_id):
            raise ValueError("run_id must match [A-Za-z0-9_-]+")
        if not _RETENTION.match(retention_class) or not retention_class.startswith(content_class):
            raise ValueError(f"retention_class {retention_class!r} must be '<content_class>-<N>d'")
        d = Path(store_dir).expanduser().resolve()
        if _inside_git_tree(d):
            raise ValueError(f"capture refuses a store inside a git work tree: {d}")
        d.mkdir(mode=0o700, parents=True, exist_ok=True)
        if d.stat().st_uid != os.geteuid():
            raise PermissionError(f"capture store not owned by this user: {d}")
        os.chmod(d, 0o700)
        self.dir, self.run_id, self.topk_fn, self.shard_size = d, run_id, topk_fn, shard_size
        self._meta = dict(model_id=model_id, model_revision=model_revision, adapter_id=adapter_id,
                          adapter_sha256=adapter_sha256, run_id=run_id, retention_class=retention_class,
                          content_class=content_class)
        self._index = open(d / f"{run_id}.index.jsonl", "xb")  # a run id is never reused
        _fsync_dir(d)
        self._q: queue.Queue = queue.Queue()
        self._exc: BaseException | None = None
        self._n = 0
        self._prev = GENESIS
        self._shard_no = 0
        self._pending: list = []
        self._stats = dict(records=0, bytes=0, busy_s=0.0)
        self._closed = False
        self._thread = threading.Thread(target=self._run, name=f"capture-{run_id}", daemon=True)
        self._thread.start()

    # ---- hot path -------------------------------------------------------------------------------
    def tap(self, tensor, *, task_id, split, hop_kind, round, step, layer, sender_role, receiver_role, adapter_sha256=None):
        if self._exc is not None:
            raise RuntimeError("capture writer failed") from self._exc
        if self._closed:
            raise RuntimeError("capture writer is closed")
        if hop_kind not in HOP_KINDS:
            raise ValueError(f"bad hop_kind {hop_kind!r}")
        if split not in SPLITS:
            raise ValueError(f"bad split {split!r}")
        meta = dict(task_id=task_id, split=split, hop_kind=hop_kind, round=round, step=step, layer=layer,
                    sender_role=sender_role, receiver_role=receiver_role, captured_at_utc=_now())
        if adapter_sha256 is not None:  # the weights that produced this hop, when they change within a run
            meta["adapter_sha256"] = adapter_sha256
        self._q.put((tensor.detach().clone(), meta))

    # ---- writer thread --------------------------------------------------------------------------
    def _run(self):
        failed = False
        while True:
            item = self._q.get()
            if item is None:
                break
            if failed:
                continue  # keep draining so tap() never blocks; the error surfaces on close()
            t0 = time.perf_counter()
            try:
                self._accept(*item)
            except BaseException as e:  # noqa: BLE001 - re-raised from close()
                self._exc, failed = e, True
            self._stats["busy_s"] += time.perf_counter() - t0
        if not failed:
            t0 = time.perf_counter()
            try:
                self._flush()
                self._seal()
            except BaseException as e:  # noqa: BLE001
                self._exc = e
            self._stats["busy_s"] += time.perf_counter() - t0

    def _accept(self, t, meta):
        c = t.cpu()
        rid = self._n + len(self._pending)
        rec = dict(record_id=rid, prev_record_sha256=None, tensor_sha256=_tensor_hash(c), shard=None,
                   offset=f"r{rid}", shape=list(c.shape), dtype=str(c.dtype), **{**self._meta, **meta},
                   topk_shadow=None, sender_gloss=None)
        self._pending.append((rec, c.contiguous()))
        if len(self._pending) >= self.shard_size:
            self._flush()

    def _flush(self):
        if not self._pending:
            return
        if self.topk_fn:  # one batched call per shard (F-8)
            shadows = self.topk_fn([t for _, t in self._pending])
            if len(shadows) != len(self._pending):
                raise ValueError(f"topk_fn returned {len(shadows)} shadows for {len(self._pending)} tensors")
            for (rec, _), sh in zip(self._pending, shadows):
                rec["topk_shadow"] = sh
        name = f"{self.run_id}.shard-{self._shard_no:05d}.safetensors"
        path = self.dir / name
        tmp = path.with_name(name + ".tmp")
        save_file({r["offset"]: t for r, t in self._pending}, str(tmp))
        with open(tmp, "rb") as f:
            os.fsync(f.fileno())
        os.replace(tmp, path)
        _fsync_dir(self.dir)
        lines = []
        for rec, _ in self._pending:  # chain assigned here, after the shard is durable
            rec["shard"], rec["prev_record_sha256"] = name, self._prev
            rec["record_sha256"] = self._prev = _record_hash(rec)
            lines.append(json.dumps(rec, sort_keys=True, separators=(",", ":")))
        self._append(lines)
        self._n += len(self._pending)
        self._stats["records"] += len(self._pending)
        self._stats["bytes"] += path.stat().st_size
        self._pending, self._shard_no = [], self._shard_no + 1

    def _append(self, lines):
        self._index.write(("\n".join(lines) + "\n").encode())
        self._index.flush()
        os.fsync(self._index.fileno())

    def _seal(self):
        seal = dict(seal=True, run_id=self.run_id, record_count=self._n, last_record_sha256=self._prev,
                    prev_record_sha256=self._prev, sealed_at_utc=_now())
        seal["record_sha256"] = _record_hash(seal)
        self._append([json.dumps(seal, sort_keys=True, separators=(",", ":"))])

    # ---- lifecycle ------------------------------------------------------------------------------
    def close(self):
        if not self._closed:
            self._closed = True
            self._q.put(None)
            self._thread.join()
            self._index.close()
        if self._exc is not None:
            raise RuntimeError("capture writer failed") from self._exc

    def stats(self) -> dict:
        return dict(self._stats)

    def __enter__(self):
        return self

    def __exit__(self, et, ev, tb):
        try:
            self.close()
        except RuntimeError:
            if et is None:
                raise


# ---- verify -------------------------------------------------------------------------------------
@dataclass
class VerifyReport:
    ok: bool
    records_verified: int
    sealed: bool
    problems: list = field(default_factory=list)
    seal_sha256: str | None = None  # anchor: record this in the git ledger so a full re-hash forgery is detectable


def _read_index(store: Path, run_id: str):
    """Return (lines, trailing_partial); lines are the newline-terminated ones."""
    raw = (store / f"{run_id}.index.jsonl").read_bytes()
    parts = raw.split(b"\n")
    return parts[:-1], parts[-1] != b""


def verify(store_dir, run_id) -> VerifyReport:
    store = Path(store_dir)
    rep = VerifyReport(False, 0, False)
    try:
        lines, partial = _read_index(store, run_id)
    except OSError as e:
        rep.problems.append(f"cannot read index: {e}")
        return rep
    prev, shard_name, shard = GENESIS, None, {}
    seen_shards, seal, used = set(), None, {}
    shard_ok = re.compile(re.escape(run_id) + r"\.shard-\d{5}\.safetensors\Z")
    for i, line in enumerate(lines):
        try:
            rec = json.loads(line)
        except ValueError:
            rep.problems.append(f"line {i}: unparseable")
            break
        if not isinstance(rec, dict):
            rep.problems.append(f"line {i}: not a JSON object")
            break
        if seal is not None:
            rep.problems.append(f"line {i}: data after seal")
            break
        if rec.get("record_sha256") != _record_hash(rec):
            rep.problems.append(f"line {i}: record_sha256 mismatch")
            break
        if rec.get("prev_record_sha256") != prev:
            rep.problems.append(f"line {i}: broken chain (prev_record_sha256)")
            break
        if rec.get("seal"):
            seal = rec
            prev = rec["record_sha256"]
            continue
        if rec.get("record_id") != rep.records_verified:
            rep.problems.append(f"line {i}: record_id {rec.get('record_id')} != {rep.records_verified}")
            break
        if not isinstance(rec.get("shard"), str) or not shard_ok.match(rec["shard"]):
            rep.problems.append(f"record {rec.get('record_id')}: shard name {rec.get('shard')!r} outside this run's pattern")
            break
        try:
            if rec["shard"] != shard_name:
                shard_name, shard = rec["shard"], load_file(str(store / rec["shard"]))
                seen_shards.add(shard_name)
            t = shard[rec["offset"]]
            used.setdefault(rec["shard"], set()).add(rec["offset"])
            shape_ok = list(t.shape) == rec["shape"] and str(t.dtype) == rec["dtype"]
        except Exception as e:  # noqa: BLE001
            rep.problems.append(f"record {rec['record_id']}: shard/tensor unreadable: {e}")
            break
        if not shape_ok:
            rep.problems.append(f"record {rec['record_id']}: shape/dtype mismatch")
            break
        if _tensor_hash(t) != rec["tensor_sha256"]:
            rep.problems.append(f"record {rec['record_id']}: tensor_sha256 mismatch")
            break
        prev = rec["record_sha256"]
        rep.records_verified += 1
    clean = not rep.problems
    if partial:
        rep.problems.append("interrupted: trailing partial record")
    if seal is None:
        rep.problems.append("unsealed (run interrupted or truncated)")
    elif clean:
        rep.sealed = True
        if seal.get("record_count") != rep.records_verified or seal.get("last_record_sha256") != seal["prev_record_sha256"]:
            rep.problems.append("seal mismatch (record_count / last_record_sha256)")
        extra = {p.name for p in store.glob(f"{run_id}.shard-*")} - seen_shards
        if extra:
            rep.problems.append(f"unreferenced shard files: {sorted(extra)}")
        for name, keys in used.items():
            stray = set(load_file(str(store / name)).keys()) - keys
            if stray:
                rep.problems.append(f"{name}: tensors no record points at: {sorted(stray)[:5]}")
        rep.seal_sha256 = seal["record_sha256"]
    rep.ok = not rep.problems and rep.sealed
    return rep


# ---- purge --------------------------------------------------------------------------------------
def purge(store_dir, *, now=None, dry_run=False) -> list:
    """Delete capture files of runs past retention; returns the run ids purged. Touches only
    <run_id>.index.jsonl and <run_id>.shard-*.safetensors[.tmp] directly inside store_dir."""
    store, now, gone = Path(store_dir), now or datetime.now(timezone.utc), []
    for idx in sorted(store.glob("*.index.jsonl")):
        run_id = idx.name[: -len(".index.jsonl")]
        if not _RUN_ID.match(run_id):
            continue
        try:
            recs = [json.loads(l) for l in idx.read_bytes().split(b"\n")[:-1]]
            first = next(r for r in recs if not r.get("seal"))
            m = re.search(r"-(\d+)d$", first["retention_class"])
            start = recs[-1]["sealed_at_utc"] if recs[-1].get("seal") else recs[-1]["captured_at_utc"]
            expires = datetime.fromisoformat(start) + timedelta(days=int(m.group(1)))
        except (ValueError, KeyError, StopIteration, AttributeError, IndexError):
            continue  # cannot establish retention: never delete
        if now < expires:
            continue
        gone.append(run_id)
        if not dry_run:
            for p in [idx, *store.glob(f"{run_id}.shard-*.safetensors*")]:
                if re.fullmatch(re.escape(run_id) + r"\.(index\.jsonl|shard-\d{5}\.safetensors(\.tmp)?)", p.name):
                    p.unlink()
    return gone


def main(argv) -> int:
    if len(argv) != 3 or argv[0] != "verify":
        print("usage: python -m clearsynapse.capture verify <store_dir> <run_id>", file=sys.stderr)
        return 2
    r = verify(argv[1], argv[2])
    if r.ok:
        print(f"OK {argv[2]}: {r.records_verified} records verified, sealed")
        return 0
    print(f"FAIL {argv[2]}: {r.records_verified} good records, sealed={r.sealed}", file=sys.stderr)
    for p in r.problems:
        print(f"  - {p}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
