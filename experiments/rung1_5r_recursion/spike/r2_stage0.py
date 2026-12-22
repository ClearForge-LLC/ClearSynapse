"""SYN-WO-1000 stage 0 (window request, FEEDBACK §10.5): does the fp32 + eager_decomposed backward on the B70 match a CPU
fp32 reference of the same inputs, element by element, at cell (40, 3)? Scotty's okay, 2026-12-22 07:12Z: one card
window of at most 15 minutes, the check only; no training.

Inputs, fixed and shared by every phase: the pinned prompt (2026-12-21) for spike item s0-1 (full and masked), the RMS
scale calibrated once on CPU fp32, and the links at identity (torch seed 0) plus a fixed perturbation, EPS * N(0, 1) on
every parameter (generator seed 1), so that no gradient is trivially zero. EPS = 1e-3 puts noise of spectral norm about
90 * EPS = 0.09 on W3; that is NOT near identity in effect: the R_in gradient norm is ~1500x the eps = 0 one, and the
loop is chaotic there (FEEDBACK, Stage 0).

Phases (each its own process; artifacts outside git under $CLEARSYNAPSE_RUN_DIR/stage0/):
  cpu --threads N   CPU fp32 reference: loss, every link gradient, per-hop gradient maxima (backward hooks).
  spread            the same inputs at two thread counts: how far pure reduction order moves each tensor through
                    245 latent steps. Sets the pass threshold (RULE below), written to the window ledger's config
                    BEFORE the window opens.
  window            the B70 part only, in one card window (card_window.py): fp32, eager_decomposed, ckpt, block 16.
                    After the confirmed restore: compared with the 16-thread CPU reference.

RULE (fixed before any B70 number exists), per tensor t (the loss, each link gradient, the per-hop maxima vector):
  rel_l2 = ||b70 - cpu|| / ||cpu||   must be <= T_t = max(10 * spread_rel_l2_t, 1e-4)
  cosine(b70, cpu)                   must be >= C_t = max(1 - T_t, 0.999)
  1e-4 is about 60x the fp32 kernel-level B70-vs-CPU error measured for the decomposed softmax, forward and backward
  (1.7e-6, r2-softmax-fix); 10x the CPU thread spread allows the B70's different reduction order to be up to an order
  of magnitude noisier than two CPU orders. If any T_t > 0.1 the check cannot tell the bug (4-36x, inf) from noise
  there, and that tensor is reported 'uninformative', not passed. A miss is a finding, not a retry.
"""
import argparse
import json
import math
import os
import time

import torch
import common as C
import xpu_attn  # noqa: F401 - registers "eager_decomposed"
from clearsynapse import paths
from rounds import Links, episode
from q3_memory import calib_scale
from r2_nan_isolate import HopGrads

CELL, BLOCK, ATTN, EPS = (40, 3), 16, "eager_decomposed", 1e-3
OUT = paths.run_dir() / "stage0"


def build(tok, model, scale=None, eps=EPS):
    items = C.synth_items(0, 8); it = items[1]
    if scale is None:
        scale, _, _ = calib_scale(tok, model, items, "cpu")
    full = C.prefill_ids(tok, it["q"], "cot", "cpu"); masked = C.prefill_ids(tok, C.mask_q(it["q"]), "cot", "cpu")
    y = tok(" " + it["gold"], return_tensors="pt", add_special_tokens=False).input_ids
    torch.manual_seed(0); L = Links(model.config.hidden_size, scale)
    g = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for p in L.parameters():
            p.add_(eps * torch.randn(p.shape, generator=g))
    return it, scale, full, masked, y, L


def run(model, L, full, masked, y, dev, cell=CELL):
    """One episode + backward on dev. Returns loss, grads (CPU fp32), per-hop maxima {tag: max|g|}, non-finite hops."""
    L = L.to(dev); tap = HopGrads()
    out = episode(model, L, full.to(dev), masked.to(dev), *cell, mode="ckpt", cap=tap, y_ids=y.to(dev), block=BLOCK)
    out["loss"].backward()
    hops = {tag: st["max_abs_finite"] for tag, fin, st in tap.order}
    return {"loss": torch.tensor([float(out["loss"].detach())], dtype=torch.float64),
            "grads": {n: (p.grad if p.grad is not None else torch.zeros_like(p)).detach().to("cpu", torch.float64)  # r = 1: R_out_rs unused
                      for n, p in L.named_parameters()},
            "hops": hops, "nonfinite_hops": [tag for tag, fin, _ in tap.order if not fin], "n_hops": out["hops"], "hook_calls": len(tap.order)}


def _hop(h, t):
    v = h.get(t)  # a true 0.0 maximum stays 0.0; a missing tag or no finite element (None) is NaN
    return float("nan") if v is None else v


def compare(b, a):
    """Per tensor rel_l2 and cosine of b against reference a (the loss, each gradient, the per-hop maxima vector).
    A zero-norm reference gives rel_l2 0 when b is zero too (flagged zero_reference) and inf otherwise. The cosine is
    None for a single number or a zero vector."""
    tags = sorted(a["hops"])
    pairs = {"loss": (b["loss"], a["loss"]), **{f"grad:{n}": (b["grads"][n], a["grads"][n]) for n in a["grads"]},
             "hop_maxima": (torch.tensor([_hop(b["hops"], t) for t in tags], dtype=torch.float64),
                            torch.tensor([_hop(a["hops"], t) for t in tags], dtype=torch.float64))}
    m = {}
    for k, (x, r) in pairs.items():
        x, r = x.flatten().double(), r.flatten().double()
        if not bool(torch.isfinite(x).all()):
            m[k] = {"finite": False, "rel_l2": None, "cosine": None}; continue
        if not bool(torch.isfinite(r).all()):
            m[k] = {"finite": True, "reference_finite": False, "rel_l2": None, "cosine": None}; continue
        nx, nr = float(x.norm()), float(r.norm())
        d = float((x - r).norm()) / nr if nr > 0 else (0.0 if nx == 0 else float("inf"))
        cos = float(torch.dot(x, r) / (nx * nr)) if nr > 0 and nx > 0 and x.numel() > 1 else None
        m[k] = {"finite": True, "rel_l2": d, "cosine": cos, "ref_norm": nr, "norm_ratio": nx / nr if nr > 0 else None,
                **({"zero_reference": True} if nr == 0 else {})}
    m["_hop_tags_match"] = sorted(b["hops"]) == tags
    return m


def threshold(spread):
    """T = max(10 x the CPU spread, 1e-4). A tensor whose spread is not finite gets no bar ("uninformative")."""
    t = {}
    for k, v in spread.items():
        if k.startswith("_"):
            continue
        s = v.get("rel_l2")
        if s is None or not math.isfinite(s):
            t[k] = {"rel_l2_max": None, "cosine_min": None, "informative": False, "why": "spread not finite"}; continue
        T = max(10 * s, 1e-4)
        t[k] = {"rel_l2_max": T, "cosine_min": max(1 - T, 0.999), "informative": T <= 0.1}
    return t


def verdict(m, thr):
    rows = {}
    for k, th in thr.items():
        v = m[k]
        if k == "hop_maxima" and not m.get("_hop_tags_match", True):  # a missing tag is also a NaN: name the cause
            rows[k] = "FAIL (hop tags differ)"
        elif not v["finite"]:  # before the bar: a non-finite device tensor fails whatever its bar (inf: the B70 bug's signature)
            rows[k] = "FAIL (non-finite)"
        elif not th["informative"]:
            rows[k] = "uninformative"
        elif v.get("reference_finite") is False:
            rows[k] = "uninformative (reference non-finite)"
        elif v.get("zero_reference") and v["rel_l2"] == 0:
            rows[k] = "trivial (both zero)"
        else:
            ok = v["rel_l2"] <= th["rel_l2_max"] and (v["cosine"] is None or v["cosine"] >= th["cosine_min"])
            rows[k] = "pass" if ok else "FAIL"
    return rows


def phase_cpu(a):
    torch.set_num_threads(a.threads)
    tok, model = C.load("cpu", "fp32"); model.set_attn_implementation(ATTN)
    it, scale, full, masked, y, L = build(tok, model)
    init = {k: v.clone() for k, v in L.state_dict().items()}
    t0 = time.time(); r = run(model, L, full, masked, y, "cpu"); secs = time.time() - t0
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / f"cpu-t{a.threads}{a.tag}.pt"
    torch.save({"scale": scale, "links_init": init, **r}, f)
    C.ledger("r2-stage0-cpu", {"cell": "40x3", "attn": ATTN, "dtype": "fp32", "device": "cpu", "mode": "ckpt", "block": BLOCK,
                               "threads": a.threads, "links": f"identity + {EPS} * N(0,1) (gen seed 1)", "item": it["id"], "scale": scale},
             {"loss": float(r["loss"]), "nonfinite_hops": len(r["nonfinite_hops"]), "hops_seen": len(r["hops"]), "hook_calls": r["hook_calls"], "seconds": round(secs, 1),
              "artifact": str(f), "grad_norms": {n: float(g.norm()) for n, g in r["grads"].items()}})


def phase_sensitivity(a):
    """Added after the window missed (no window, CPU only): the same CPU fp32 run at 16 threads with the RMS scale moved by
    a relative --scale-rel. A thread-count change may leave each op's reduction order nearly intact, so the thread spread
    can understate how far 245 latent steps amplify a 1e-6-sized difference; this measures it directly."""
    torch.set_num_threads(16)
    ref = torch.load(OUT / "cpu-t16.pt")
    tok, model = C.load("cpu", "fp32"); model.set_attn_implementation(ATTN)
    base = ref
    if a.eps != EPS:  # another link perturbation: its own unmoved base run, same scale
        base = run(model, build(tok, model, ref["scale"], a.eps)[5], *build(tok, model, ref["scale"], a.eps)[2:5], "cpu")
    it, scale, full, masked, y, L = build(tok, model, ref["scale"] * (1 + a.scale_rel), a.eps)
    r = run(model, L, full, masked, y, "cpu")
    torch.save(r, OUT / f"sens-eps{a.eps:g}-s{a.scale_rel:+g}.pt")
    m = compare(r, base)
    C.ledger("r2-stage0-sensitivity", {"cell": "40x3", "attn": ATTN, "dtype": "fp32", "device": "cpu", "threads": 16, "scale_rel": a.scale_rel,
                                       "links": f"identity + {a.eps} * N(0,1) (gen seed 1)", "reference": "cpu-t16.pt" if a.eps == EPS else "own base run"},
             {"loss": float(r["loss"]), "base_loss": float(base["loss"]), "comparison": m})


def phase_noise(a):
    """Added after the window missed (no window, CPU only): emulate a device whose matmuls round differently. Every
    nn.Linear weight in the frozen base and the links is multiplied once by (1 + sigma * N(0, 1)), drawn from a
    generator seeded --seed; sigma 5e-7 matches the B70's measured fp32 linear error against float64 (8.1e-7, CPU
    2.5e-7: r2-fp32-kernels). A static weight jitter, not a per-call output jitter: ckpt recomputes the forward during
    backward, and per-call noise would give the gradients a different trajectory from the loss (the first version of
    this phase did that; its ledgers, 0819-0826Z, are void). Same inputs as the reference otherwise (16 threads,
    eps 1e-3). Compared with cpu-t16.pt."""
    torch.set_num_threads(16)
    ref = torch.load(OUT / "cpu-t16.pt")
    tok, model = C.load("cpu", "fp32"); model.set_attn_implementation(ATTN)
    it, scale, full, masked, y, L = build(tok, model, ref["scale"])
    g = torch.Generator().manual_seed(a.seed)
    lin = [mod for mod in [*model.modules(), *L.modules()] if isinstance(mod, torch.nn.Linear)]
    with torch.no_grad():
        for mod in lin:
            mod.weight.mul_(1 + a.sigma * torch.randn(mod.weight.shape, generator=g, dtype=mod.weight.dtype))
    r = run(model, L, full, masked, y, "cpu")
    torch.save(r, OUT / f"noise-w-s{a.sigma:g}-seed{a.seed}.pt")
    m = compare(r, ref)
    C.ledger("r2-stage0-noise", {"cell": "40x3", "attn": ATTN, "dtype": "fp32", "device": "cpu", "threads": 16, "sigma": a.sigma, "seed": a.seed,
                                 "jitter": "static, on every nn.Linear weight", "links": f"identity + {EPS} * N(0,1) (gen seed 1)",
                                 "reference": "cpu-t16.pt", "linears": len(lin)},
             {"loss": float(r["loss"]), "comparison": m})


def phase_spread(a):
    ref, other = torch.load(OUT / "cpu-t16.pt"), torch.load(OUT / "cpu-t8.pt")
    m = compare(other, ref); thr = threshold(m)
    (OUT / "threshold.json").write_text(json.dumps({"spread": m, "threshold": thr}, indent=1))
    C.ledger("r2-stage0-spread", {"reference": "cpu-t16.pt", "other": "cpu-t8.pt", "rule": __doc__.split("\nRULE")[1].strip()[:900]},
             {"spread": m, "threshold": thr})


def phase_window(a):
    from card_window import Window
    thr_file = json.loads((OUT / "threshold.json").read_text())
    ref = torch.load(OUT / "cpu-t16.pt")
    config = dict(cell="40x3", attn=ATTN, dtype="bf16" if a.rehearse else "fp32", device="xpu", mode="ckpt", block=BLOCK,
                  links=f"identity + {EPS} * N(0,1) (gen seed 1)", reference="cpu-t16.pt (CPU fp32, 16 threads)",
                  threshold=thr_file["threshold"], rule=__doc__.split("\nRULE")[1].strip()[:900],
                  okay="Scotty, 2026-12-22 07:12Z: stage 0 check run only, one window of at most 15 minutes")
    W = Window("r2-stage0-window", config, a.furnace, a.deadline_min, a.rehearse)
    tok, model = C.load("cpu", "bf16" if a.rehearse else "fp32"); model.set_attn_implementation(ATTN)
    it, scale, full, masked, y, L = build(tok, model, ref["scale"])
    assert all(torch.equal(L.state_dict()[k], v) for k, v in ref["links_init"].items()), "links differ from the reference's"
    config.update(item=it["id"], scale=scale)
    got = {}

    def measure():
        t0 = time.time(); model.to("xpu"); torch.xpu.synchronize(); to_s = time.time() - t0
        torch.xpu.reset_peak_memory_stats()
        t1 = C.now("xpu"); got.update(run(model, L, full, masked, y, "xpu")); t2 = C.now("xpu")
        W.res.update(measurement={"model_to_xpu_s": round(to_s, 1), "fwd_bwd_s": round(t2 - t1, 1), "loss": float(got["loss"]),
                                  "peak_alloc_gib": round(torch.xpu.max_memory_allocated() / 2**30, 2),
                                  "nonfinite_hops": len(got["nonfinite_hops"]), "hops_seen": len(got["hops"])})

    def finish():
        if not got:
            return
        torch.save(got, OUT / ("xpu-rehearsal.pt" if a.rehearse else "xpu.pt"))
        m = compare(got, ref)
        W.res.update(comparison=m, verdict=verdict(m, thr_file["threshold"]))

    W.run(measure, release=lambda: (model.to("cpu"), L.to("cpu")), finish=finish)  # L was moved in place by run()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["cpu", "spread", "window", "sensitivity", "noise"])
    ap.add_argument("--threads", type=int, default=16); ap.add_argument("--scale-rel", type=float, default=1e-6); ap.add_argument("--eps", type=float, default=EPS)
    ap.add_argument("--sigma", type=float, default=5e-7); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="", help="cpu phase: suffix for the artifact, so a re-run never overwrites the reference")
    ap.add_argument("--furnace", default=os.path.expanduser("~/clearsynapse-run/furnace777-c705ab3"))
    ap.add_argument("--deadline-min", type=float, default=10)
    ap.add_argument("--rehearse", action="store_true", help="no window: bf16 beside the resident model, the same code otherwise")
    a = ap.parse_args()
    {"cpu": phase_cpu, "spread": phase_spread, "window": phase_window, "sensitivity": phase_sensitivity, "noise": phase_noise}[a.phase](a)


if __name__ == "__main__":
    C.guarded("r2-stage0", main)
