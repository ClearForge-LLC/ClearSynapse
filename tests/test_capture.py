import json, subprocess, sys, threading, time
from pathlib import Path
from datetime import datetime, timedelta, timezone

import pytest
import torch

from clearsynapse import capture
from clearsynapse.capture import CaptureWriter, purge, verify

ROOT = Path(__file__).resolve().parent.parent
KW = dict(task_id="t0", split="dev", hop_kind="inner-step", round=0, step=0, layer=-1,
          sender_role="a", receiver_role="b")


def writer(d, run="run1", **kw):
    kw.setdefault("content_class", "synthetic")
    return CaptureWriter(d, run, model_id="m", model_revision="rev", **kw)


def make(d, run="run1", n=5, **kw):
    with writer(d, run, **kw) as w:
        for i in range(n):
            dt = torch.bfloat16 if i % 2 else torch.float32
            w.tap(torch.randn(3, 4, dtype=dt) + i, **{**KW, "step": i})
    return d / f"{run}.index.jsonl"


def lines(p):
    return p.read_bytes().split(b"\n")[:-1]


def test_roundtrip(tmp_path):
    make(tmp_path, shard_size=2)  # 3 shards
    r = verify(tmp_path, "run1")
    assert r.ok and r.sealed and r.records_verified == 5 and not r.problems
    assert len(list(tmp_path.glob("run1.shard-*.safetensors"))) == 3
    rec = json.loads(lines(tmp_path / "run1.index.jsonl")[0])
    assert rec["prev_record_sha256"] == "0" * 64 and rec["sender_gloss"] is None and rec["offset"] == "r0"
    assert (tmp_path.stat().st_mode & 0o777) == 0o700


def test_cli(tmp_path):
    make(tmp_path)
    ok = subprocess.run([sys.executable, "-m", "clearsynapse.capture", "verify", str(tmp_path), "run1"], capture_output=True, text=True, cwd=ROOT)
    assert ok.returncode == 0 and ok.stdout.startswith("OK")
    idx = tmp_path / "run1.index.jsonl"
    idx.write_bytes(b"\n".join(lines(idx)[1:]) + b"\n")
    bad = subprocess.run([sys.executable, "-m", "clearsynapse.capture", "verify", str(tmp_path), "run1"], capture_output=True, text=True, cwd=ROOT)
    assert bad.returncode != 0 and bad.stderr


def test_flipped_shard_byte(tmp_path):
    make(tmp_path)
    s = next(tmp_path.glob("run1.shard-*.safetensors"))
    b = bytearray(s.read_bytes())
    b[-3] ^= 0xFF
    s.write_bytes(bytes(b))
    assert not verify(tmp_path, "run1").ok


def test_deleted_line(tmp_path):
    idx = make(tmp_path)
    ls = lines(idx)
    del ls[2]
    idx.write_bytes(b"\n".join(ls) + b"\n")
    r = verify(tmp_path, "run1")
    assert not r.ok and r.records_verified == 2


def test_swapped_lines(tmp_path):
    idx = make(tmp_path)
    ls = lines(idx)
    ls[1], ls[2] = ls[2], ls[1]
    idx.write_bytes(b"\n".join(ls) + b"\n")
    assert not verify(tmp_path, "run1").ok


def test_edited_field(tmp_path):
    idx = make(tmp_path)
    idx.write_bytes(idx.read_bytes().replace(b'"task_id":"t0"', b'"task_id":"tX"', 1))
    r = verify(tmp_path, "run1")
    assert not r.ok and r.records_verified == 0


def test_refuses_git_tree(tmp_path):
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    with pytest.raises(ValueError):
        writer(tmp_path / "sub" / "cap")
    out = tmp_path.parent / f"{tmp_path.name}-link"
    out.symlink_to(tmp_path)
    with pytest.raises(ValueError):
        writer(out)


@pytest.mark.parametrize("cc", ["non-synthetic", "whatever"])
def test_refuses_content_class(tmp_path, cc):
    with pytest.raises(ValueError):
        writer(tmp_path, content_class=cc)


def test_truncated_mid_line(tmp_path):
    idx = make(tmp_path)
    b = idx.read_bytes()
    last_nl = b[:-1].rfind(b"\n")  # drop the seal and cut the last record in half
    prev_start = b[:last_nl].rfind(b"\n") + 1
    idx.write_bytes(b[: prev_start + (last_nl - prev_start) // 2])
    r = verify(tmp_path, "run1")
    assert not r.ok and not r.sealed and r.records_verified == 4
    assert any("trailing partial" in p for p in r.problems)


def test_shard_without_index_and_no_seal(tmp_path):
    idx = make(tmp_path, shard_size=2)  # shards of 2,2,1
    ls = lines(idx)
    idx.write_bytes(b"\n".join(ls[:2]) + b"\n")  # shard 0 indexed; later shards "never appended", no seal
    r = verify(tmp_path, "run1")
    assert not r.ok and not r.sealed and r.records_verified == 2
    assert any("unsealed" in p for p in r.problems)


def test_missing_seal(tmp_path):
    idx = make(tmp_path)
    idx.write_bytes(b"\n".join(lines(idx)[:-1]) + b"\n")
    r = verify(tmp_path, "run1")
    assert not r.ok and not r.sealed and r.records_verified == 5
    assert any("unsealed" in p for p in r.problems)


def test_topk_off_hot_path(tmp_path):
    gate, entered = threading.Event(), threading.Event()
    main = threading.current_thread()

    def topk(ts):
        assert threading.current_thread() is not main
        entered.set()
        gate.wait(10)
        return [[["tok", 0.5]] for _ in ts]

    w = writer(tmp_path, topk_fn=topk, shard_size=1)
    t0 = time.perf_counter()
    for i in range(20):
        w.tap(torch.randn(8), **KW)  # writer is blocked inside topk_fn; tap must not wait
    assert time.perf_counter() - t0 < 1.0
    assert entered.wait(5)
    gate.set()
    w.close()
    assert json.loads(lines(tmp_path / "run1.index.jsonl")[0])["topk_shadow"] == [["tok", 0.5]]
    assert verify(tmp_path, "run1").ok and w.stats()["records"] == 20


def test_tap_does_not_hash(tmp_path, monkeypatch):
    gate = threading.Event()
    w = writer(tmp_path, topk_fn=lambda ts: [gate.wait(10)] * len(ts), shard_size=1)
    w.tap(torch.randn(4), **KW)  # writer thread now hashes it then blocks in topk_fn
    time.sleep(0.2)
    calls = []
    orig = capture._tensor_hash
    monkeypatch.setattr(capture, "_tensor_hash", lambda t: calls.append(1) or orig(t))
    for _ in range(5):
        w.tap(torch.randn(4), **KW)
    assert calls == []  # nothing hashed on the caller's thread, writer is still blocked
    gate.set()
    w.close()
    assert len(calls) == 5


def test_bad_tap_args_and_writer_error_surfaces(tmp_path):
    w = writer(tmp_path, topk_fn=lambda ts: 1 / 0)
    with pytest.raises(ValueError):
        w.tap(torch.zeros(1), **{**KW, "hop_kind": "x"})
    with pytest.raises(ValueError):
        w.tap(torch.zeros(1), **{**KW, "split": "x"})
    w.tap(torch.zeros(1), **KW)
    with pytest.raises(RuntimeError):
        w.close()


def test_purge(tmp_path):
    make(tmp_path, "old")
    make(tmp_path, "new")
    other = tmp_path / "ledger.json"
    other.write_text("{}")
    future = datetime.now(timezone.utc) + timedelta(days=91)
    idx = tmp_path / "old.index.jsonl"
    old = (datetime.now(timezone.utc) - timedelta(days=100)).isoformat()
    ls = [json.loads(l) for l in lines(idx)]
    ls[-1]["sealed_at_utc"] = old  # hash is now stale, purge reads retention only
    idx.write_bytes(b"\n".join(json.dumps(l).encode() for l in ls) + b"\n")
    assert purge(tmp_path, dry_run=True) == ["old"] and idx.exists()
    assert purge(tmp_path) == ["old"]
    assert not list(tmp_path.glob("old.*"))
    assert (tmp_path / "new.index.jsonl").exists() and list(tmp_path.glob("new.shard-*")) and other.exists()
    assert purge(tmp_path, now=future) == ["new"] and other.exists()


# ---- adversarial-pass findings (SYN-WO-1000 §5) ---------------------------------------------------
def _rehash_chain(idx):
    """Re-hash every record and the seal: what an attacker with write access can always do."""
    from clearsynapse.capture import _record_hash
    out, prev = [], "0" * 64
    for l in lines(idx):
        r = json.loads(l)
        r["prev_record_sha256"] = prev
        if r.get("seal"):
            r["last_record_sha256"] = prev
        r["record_sha256"] = prev = _record_hash(r)
        out.append(json.dumps(r, sort_keys=True, separators=(",", ":")).encode())
    idx.write_bytes(b"\n".join(out) + b"\n")


def test_seal_anchor_detects_full_rehash_forgery(tmp_path):
    idx = make(tmp_path)
    anchor = verify(tmp_path, "run1").seal_sha256
    assert anchor and len(anchor) == 64
    recs = [json.loads(l) for l in lines(idx)]
    recs[0]["task_id"] = "forged"
    idx.write_bytes(b"\n".join(json.dumps(r, sort_keys=True, separators=(",", ":")).encode() for r in recs) + b"\n")
    _rehash_chain(idx)
    r = verify(tmp_path, "run1")
    assert r.ok  # unkeyed chain: a full re-hash passes on its own...
    assert r.seal_sha256 != anchor  # ...but not against the anchor recorded in the git ledger


def test_shard_path_outside_pattern_refused(tmp_path):
    idx = make(tmp_path)
    recs = [json.loads(l) for l in lines(idx)]
    recs[0]["shard"] = "../elsewhere.safetensors"
    idx.write_bytes(b"\n".join(json.dumps(r, sort_keys=True, separators=(",", ":")).encode() for r in recs) + b"\n")
    _rehash_chain(idx)
    r = verify(tmp_path, "run1")
    assert not r.ok and any("outside this run's pattern" in p for p in r.problems)


def test_smuggled_tensor_in_shard(tmp_path):
    from safetensors.torch import load_file, save_file
    make(tmp_path)
    s = next(tmp_path.glob("run1.shard-*.safetensors"))
    d = load_file(str(s)); d["smuggled"] = torch.zeros(2)
    save_file(d, str(s))
    r = verify(tmp_path, "run1")
    assert not r.ok and any("no record points at" in p for p in r.problems)


@pytest.mark.parametrize("junk", [b"[]", b"null", b"42"])
def test_non_object_line_fails_cleanly(tmp_path, junk):
    idx = make(tmp_path)
    ls = lines(idx)
    idx.write_bytes(b"\n".join([ls[0], junk, *ls[1:]]) + b"\n")
    r = verify(tmp_path, "run1")
    assert not r.ok and any("not a JSON object" in p for p in r.problems)


@pytest.mark.parametrize("ret", ["forever", "synthetic", "public-benchmark-90d", "synthetic-90d\n"])
def test_bad_retention_refused(tmp_path, ret):
    with pytest.raises(ValueError):
        writer(tmp_path, retention_class=ret)


def test_per_record_adapter_hash(tmp_path):
    with writer(tmp_path, adapter_sha256="init") as w:
        w.tap(torch.ones(2), **KW)
        w.tap(torch.ones(2), **{**KW, "step": 1}, adapter_sha256="after-epoch-4")
    recs = [json.loads(l) for l in lines(tmp_path / "run1.index.jsonl")[:-1]]
    assert [r["adapter_sha256"] for r in recs] == ["init", "after-epoch-4"]


# ---- one test per verify/purge guard, each asserting that guard's own message (mutation pass) ------------
def _recs(idx):
    return [json.loads(l) for l in lines(idx)]


def _write(idx, recs, rechain=True):
    idx.write_bytes(b"\n".join(json.dumps(r, sort_keys=True, separators=(",", ":")).encode() for r in recs) + b"\n")
    if rechain:
        _rehash_chain(idx)


def _problems(d):
    r = verify(d, "run1")
    assert not r.ok
    return " | ".join(r.problems)


def test_guard_chain_link(tmp_path):
    from clearsynapse.capture import _record_hash
    idx = make(tmp_path)
    recs = _recs(idx)
    recs[2]["prev_record_sha256"] = "f" * 64
    recs[2]["record_sha256"] = _record_hash(recs[2])  # self-consistent record, broken link
    _write(idx, recs, rechain=False)
    assert "broken chain" in _problems(tmp_path)


def test_guard_record_id_sequence(tmp_path):
    idx = make(tmp_path)
    recs = _recs(idx)
    recs[1]["record_id"] = 7
    _write(idx, recs)
    assert "record_id 7 != 1" in _problems(tmp_path)


def test_guard_shape_dtype(tmp_path):
    idx = make(tmp_path)
    recs = _recs(idx)
    recs[0]["shape"] = [4, 3]
    _write(idx, recs)
    assert "shape/dtype mismatch" in _problems(tmp_path)


def test_guard_data_after_seal(tmp_path):
    idx = make(tmp_path)
    recs = _recs(idx)
    extra = dict(recs[0]); extra["record_id"] = 99
    _write(idx, recs + [extra])
    assert "data after seal" in _problems(tmp_path)


def test_guard_seal_count(tmp_path):
    idx = make(tmp_path)
    recs = _recs(idx)
    recs[-1]["record_count"] = 4
    _write(idx, recs)
    assert "seal mismatch" in _problems(tmp_path)


def test_guard_unreferenced_shard_in_sealed_run(tmp_path):
    make(tmp_path)
    s = next(tmp_path.glob("run1.shard-*.safetensors"))
    (tmp_path / "run1.shard-00099.safetensors").write_bytes(s.read_bytes())
    assert "unreferenced shard files" in _problems(tmp_path)


def test_guard_purge_only_exact_capture_names(tmp_path):
    make(tmp_path, "old")
    look_alike = tmp_path / "old.shard-x.safetensors.bak"
    look_alike.write_text("not a capture shard")
    idx = tmp_path / "old.index.jsonl"
    ls = [json.loads(l) for l in lines(idx)]
    ls[-1]["sealed_at_utc"] = (datetime.now(timezone.utc) - timedelta(days=100)).isoformat()
    idx.write_bytes(b"\n".join(json.dumps(l).encode() for l in ls) + b"\n")
    assert purge(tmp_path) == ["old"] and look_alike.exists()


def test_guard_writer_run_id(tmp_path):
    with pytest.raises(ValueError):
        writer(tmp_path, run="a/../b")


@pytest.mark.parametrize("cls", ["synth", "", "s"])
def test_guard_content_class_prefix_of_retention(tmp_path, cls):
    # the retention check alone accepts these (retention "synthetic-90d" starts with each); only the content-class check refuses
    with pytest.raises(ValueError, match="content_class"):
        writer(tmp_path, content_class=cls, retention_class="synthetic-90d")


def test_topk_batched_once_per_shard(tmp_path):
    calls = []

    def topk(ts):
        calls.append(len(ts))
        return [[["n", float(t.sum())]] for t in ts]

    with writer(tmp_path, topk_fn=topk, shard_size=4) as w:
        for i in range(10):
            w.tap(torch.full((3,), float(i)), **KW)
    assert calls == [4, 4, 2]
    recs = [json.loads(l) for l in lines(tmp_path / "run1.index.jsonl")[:-1]]
    assert [r["topk_shadow"][0][1] for r in recs] == [3.0 * i for i in range(10)]  # each shadow on its own record
    assert verify(tmp_path, "run1").ok


def test_topk_wrong_count_fails_the_writer(tmp_path):
    w = writer(tmp_path, topk_fn=lambda ts: [], shard_size=2)
    w.tap(torch.zeros(2), **KW); w.tap(torch.zeros(2), **KW)
    with pytest.raises(RuntimeError):
        w.close()
