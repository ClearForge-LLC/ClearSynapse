"""Shared spike plumbing for SYN-WO-1000: model load, device-aware greedy, items, timing, ledger.

Spike-grade. The June pilots and the Rung 1 code stay untouched (SYN-WO-0100 owns them); this
module imports `build_prefill` from Rung 1 and re-implements only the one primitive that is
CPU-bound there (`greedy_from_embeds` builds `torch.tensor([[nxt]])` on the CPU).
"""
import datetime, hashlib, importlib.metadata as md, json, os, random, re, subprocess, sys, time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "experiments" / "rung1_nl_vs_latent"))
sys.path.insert(0, str(REPO / "experiments" / "rung1_5_trained_bridge"))
sys.path.insert(0, str(REPO / "data"))

import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402
from test_a_v4 import build_prefill  # noqa: E402,F401  (faithful chat-templated prefill)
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
    ids = build_prefill(tok, q, mode)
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
    return bool(subprocess.run(["git", "-C", str(REPO), "status", "--porcelain"], capture_output=True, text=True).stdout.strip())


def versions():
    keep = ("torch", "transformers", "safetensors", "tokenizers", "huggingface_hub", "numpy", "intel-sycl-rt", "triton-xpu")
    v = {d.metadata["Name"].lower(): d.version for d in md.distributions() if d.metadata["Name"].lower() in keep}
    v["python"] = sys.version.split()[0]
    return v


def ledger(name, config, results, status="completed", seeds=None, notes=None):
    """One JSON file per run (invariants 8, 9). Spike runs land under results/spike/."""
    RESULTS.mkdir(parents=True, exist_ok=True)
    ts = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    entry = {
        "run_id": f"{name}-{ts}", "work_order": "SYN-WO-1000 spike", "status": status,
        "git_sha": git_sha(), "git_dirty": git_dirty(), "script": sys.argv[0],
        "model_id": paths.model_id(), "model_revision": paths.model_revision(),
        "packages": versions(), "seeds": seeds or {}, "config": config, "results": results,
        "notes": notes, "written_at_utc": ts,
    }
    p = RESULTS / f"{entry['run_id']}.json"
    p.write_text(json.dumps(entry, indent=2) + "\n")
    print(f"[ledger] {p}", flush=True)
    return p


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def guarded(name, fn):
    """Run fn(); if it raises, still write a ledger entry with status=crashed (invariant 8), then re-raise."""
    import traceback
    try:
        return fn()
    except BaseException as e:
        ledger(name, {"argv": sys.argv}, {}, status="crashed", notes={"error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()[-2000:]})
        raise
