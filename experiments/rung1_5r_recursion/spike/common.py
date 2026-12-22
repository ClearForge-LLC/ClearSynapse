"""Shared spike plumbing for SYN-WO-1000: model load, device-aware greedy, items, timing, ledger.

Spike-grade. The June pilots and the Rung 1 code stay untouched (SYN-WO-0100 owns them); this
module builds every prompt with Rung 1's `build_prefill` through the F-13 date pin
(`experiments/rung1_5r_recursion/pinned_prefill.py`) and re-implements only the one primitive that is
CPU-bound there (`greedy_from_embeds` builds `torch.tensor([[nxt]])` on the CPU).
"""
import datetime, hashlib, importlib.metadata as md, json, os, random, re, subprocess, sys, time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "experiments" / "rung1_5r_recursion"))
sys.path.insert(0, str(REPO / "experiments" / "rung1_5_trained_bridge"))
sys.path.insert(0, str(REPO / "data"))

# CLEARSYNAPSE_DEVICE=cpu (architect rulings on F-26): a CPU-only run never starts the XPU runtime, never takes card
# memory and holds no handle on /dev/dri. Before transformers is imported (its masking_utils asks
# torch.xpu.is_available() at import), the card is reported absent, and anything that would start the XPU runtime
# (.to("xpu"), torch.xpu.synchronize, get_device_properties, ...: all go through torch.xpu._lazy_init) raises.
# Autograd's first backward still enumerates the devices from C++, past these stubs: ZE_AFFINITY_MASK=99 (no such
# device) makes Level Zero close what it opened for that, so no handle is held. The runtime still opens and closes the
# render nodes to enumerate them (measured with strace); only a CPU-only torch build avoids that (F-26, option 1,
# parked). The mask is read at enumeration, so setting it here works even if torch was imported first.
# Unset: today's behaviour (the window driver is unchanged).
CPU_ONLY = os.environ.get("CLEARSYNAPSE_DEVICE") == "cpu"
if CPU_ONLY:
    os.environ.setdefault("ZE_AFFINITY_MASK", "99")

import torch  # noqa: E402


def _no_card(*_a, **_k):
    raise RuntimeError("CLEARSYNAPSE_DEVICE=cpu: this run is CPU-only and may not use the card (torch.xpu)")


if CPU_ONLY:
    if "transformers.masking_utils" in sys.modules:
        raise SystemExit("CLEARSYNAPSE_DEVICE=cpu: transformers was imported before common, so it has already asked "
                         "for the card; import common first")
    torch.xpu.is_available = lambda: False
    torch.xpu.device_count = lambda: 0
    torch.xpu._lazy_init = _no_card
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402
import pinned_prefill  # noqa: E402  (F-13: test_a_v4.build_prefill with the date pinned)
import stabilizer  # noqa: E402  (ROUND-SPEC §9)
import gen_synth  # noqa: E402
from clearsynapse import paths  # noqa: E402

RESULTS = REPO / "experiments" / "rung1_5r_recursion" / "results" / "spike"
DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16}


def load(device, dtype):
    tok = AutoTokenizer.from_pretrained(paths.model_id(), revision=paths.model_revision())
    model = AutoModelForCausalLM.from_pretrained(
        paths.model_id(), revision=paths.model_revision(), dtype=DTYPES[dtype]).to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return tok, model


def sync(device):
    if str(device).startswith("xpu"):
        torch.xpu.synchronize()


def now(device):
    sync(device)
    return time.perf_counter()


def prefill_ids(tok, q, mode, device):
    ids = pinned_prefill.build_prefill_pinned(tok, q, mode)
    if ids.dim() == 1:
        ids = ids.unsqueeze(0)
    return ids.to(device)


@torch.no_grad()
def greedy(model, start_embeds, max_new, eos_id, past=None):
    """Device-aware twin of test_a_v4.greedy_from_embeds: same loop, same stopping rule."""
    emb = model.get_input_embeddings()
    dev = start_embeds.device
    ids, cur = [], start_embeds
    for _ in range(max_new):
        out = model(inputs_embeds=cur, past_key_values=past, use_cache=True)
        past = out.past_key_values
        nxt = int(out.logits[:, -1, :].argmax(-1))
        if eos_id is not None and nxt == eos_id:
            break
        ids.append(nxt)
        cur = emb(torch.tensor([[nxt]], device=dev))
    return ids, past


def topk_shadow(tok, model):
    """Capture's top-k shadow (architecture §5.1): each tensor's last position through a CPU copy of the LM head, in the
    writer thread, batched: one GEMM per shard (F-8). Returns one 10-entry shadow per tensor."""
    W = model.lm_head.weight.detach().float().cpu(); ls = model.config.logits_scaling
    words = {}

    def fn(ts):
        x = torch.stack([t.float().reshape(-1, t.shape[-1])[-1] for t in ts])
        P, I = torch.softmax((x @ W.T) / ls, -1).topk(10)
        return [[[words.setdefault(int(k), tok.decode([int(k)])), round(float(v), 4)] for v, k in zip(p, i)] for p, i in zip(P, I)]
    return fn


def mask_q(q):
    return re.sub(r"-?\d+", "some", q)


def synth_items(seed, n):
    """Items from gen_synth.one with its own RNG stream: seed 0 reproduces gen_synth.py's order."""
    rng = random.Random(seed)
    out = []
    for i in range(n):
        q, a = gen_synth.one(rng)
        out.append({"id": f"s{seed}-{i}", "q": q, "gold": str(a)})
    return out


def first_int(s):
    """June seq_additive's scorer, kept verbatim for the port."""
    m = re.search(r"-?\d+", s.replace(",", ""))
    return m.group(0) if m else None


def git_sha():
    return subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()


def git_dirty():
    # ledger entries written by earlier runs are records, not code: they do not make a run's code dirty
    return bool(subprocess.run(["git", "-C", str(REPO), "status", "--porcelain", "--", ".", ":(exclude)experiments/*/results/**"],
                               capture_output=True, text=True).stdout.strip())


def versions():
    keep = ("torch", "transformers", "safetensors", "tokenizers", "huggingface_hub", "numpy", "intel-sycl-rt", "triton-xpu")
    v = {d.metadata["Name"].lower(): d.version for d in md.distributions() if d.metadata["Name"].lower() in keep}
    v["python"] = sys.version.split()[0]
    return v


_RUN = {}  # set once by start_run(): run id, ledger path, provenance read BEFORE any work


def _code_sha256():
    """Hash of the code a run actually loaded (spike/*.py, run_spike.sh, rung1_5r_recursion/*.py, the Rung 1 prompt
    builder test_a_v4.py, clearsynapse/*.py), read at start."""
    h = hashlib.sha256()
    here = Path(__file__).parent
    prompt = REPO / "experiments" / "rung1_nl_vs_latent" / "test_a_v4.py"
    for f in sorted([*here.glob("*.py"), here / "run_spike.sh", *here.parent.glob("*.py"), prompt, *(REPO / "clearsynapse").glob("*.py")]):
        h.update(f.name.encode()); h.update(f.read_bytes())
    return h.hexdigest()


def _env():
    e = {k: v for k, v in os.environ.items() if k.startswith("CLEARSYNAPSE_") or k in ("OMP_NUM_THREADS", "HF_HUB_OFFLINE", "ZE_AFFINITY_MASK")}
    e["torch_num_threads"] = torch.get_num_threads()  # CPU fp32 results depend on it (F-16), set or not
    return e


def _xpu():
    """The card's name and driver, only for a run that has itself started the XPU runtime. torch.xpu.is_initialized()
    reads a Python flag and opens nothing, so a CPU-only run's record never touches the card. Until this change every
    record probed torch.xpu.is_available() and get_device_properties(0), from every run, CPU or not (FEEDBACK F-26)."""
    if not torch.xpu.is_initialized():
        return {"xpu_device": "not queried: this run did not use the card"}
    try:
        pr = torch.xpu.get_device_properties(0)
        return {"xpu_device": pr.name, "xpu_driver_version": getattr(pr, "driver_version", None)}
    except Exception as x:  # noqa: BLE001
        return {"xpu_probe_error": str(x)}


def _clean(o):  # strict JSON: NaN/inf become strings
    if isinstance(o, float) and (o != o or o in (float("inf"), float("-inf"))):
        return str(o)
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    return o


def start_run(name):
    """Write a status=started ledger entry before any work (invariant 8: a SIGKILL or OOM kill still leaves a record)."""
    RESULTS.mkdir(parents=True, exist_ok=True)
    now = datetime.datetime.now(datetime.timezone.utc)
    rid = f"{name}-{now.strftime('%Y%m%dT%H%M%S')}{now.microsecond // 1000:03d}Z-{os.getpid()}"
    _RUN.update(run_id=rid, path=RESULTS / f"{rid}.json", started_at_utc=now.isoformat(), git_sha=git_sha(), git_dirty=git_dirty(),
                code_sha256=_code_sha256(), argv=sys.argv, env=_env())
    _write({"status": "started", "config": {"prompt": _prompt_provenance()},
            "notes": "if this is still 'started', the process died without reaching its final write"})
    return rid


def _write(fields):
    entry = {"run_id": _RUN["run_id"], "work_order": "SYN-WO-1000 spike", "git_sha_at_start": _RUN["git_sha"],
             "git_dirty_at_start": _RUN["git_dirty"], "code_sha256": _RUN["code_sha256"], "argv": _RUN["argv"], "env": {**_RUN["env"], **_xpu()},
             "model_id": paths.model_id(), "model_revision": paths.model_revision(), "packages": versions(),
             "started_at_utc": _RUN["started_at_utc"], "written_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(), **fields}
    tmp = _RUN["path"].with_suffix(".json.tmp")
    tmp.write_text(json.dumps(_clean(entry), indent=2, allow_nan=False) + "\n"); os.replace(tmp, _RUN["path"])
    print(f"[ledger] {_RUN['path']}", flush=True)
    return _RUN["path"]


_PROMPT = {}


def _prompt_provenance():
    """pinned_prefill.provenance of the pinned model's tokenizer, read once per process. A ledger is still written if
    the tokenizer cannot be read: the hash is then None and the error says why."""
    if not _PROMPT:
        try:
            _PROMPT.update(pinned_prefill.provenance(AutoTokenizer.from_pretrained(paths.model_id(), revision=paths.model_revision())))
        except Exception as e:  # noqa: BLE001 - provenance must not cost the ledger entry
            _PROMPT.update(pinned_prefill.provenance(None), error=f"{type(e).__name__}: {e}"[:300])
    return dict(_PROMPT)


def ledger(name, config, results, status="completed", seeds=None, notes=None):
    """Final ledger entry (invariants 8, 9); replaces this run's 'started' entry. Spike runs land under results/spike/."""
    if not _RUN:
        start_run(name)
    config = {**config, "prompt": _prompt_provenance()}  # F-13: pinned date + chat-template hash in every config
    if config.get("kind") == "training":  # ROUND-SPEC §9: every training ledger carries the stabilizer's step records
        stabilizer.check_training_results(results)
    _RUN["last"] = {"status": status, "seeds": seeds or {}, "config": config, "results": results, "notes": notes}
    return _write(_RUN["last"])


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def guarded(name, fn):
    """Write a 'started' entry, run fn(); on an exception still write status=crashed (invariant 8), then re-raise.
    SIGKILL / OOM-kill / SIGTERM leave the 'started' entry, which says so."""
    import signal, traceback
    start_run(name)
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt("SIGTERM")))
    try:
        return fn()
    except BaseException as e:
        last = _RUN.get("last", {})  # keep what the run already wrote (a window's events, partial results): never overwrite it
        ledger(name, last.get("config", {"argv": sys.argv}), last.get("results", {}), status="crashed", seeds=last.get("seeds"),
               notes={"status_before_crash": last.get("status"), "error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()[-2000:]})
        raise
