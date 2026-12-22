"""SYN-WO-1000 stage 0 redesign (architect, 2026-12-22): CPU only. No card window, and the resident model is not touched.
Every job runs under nice -n 19.

Stage 0's element-wise check at (40, 3) could not discriminate, because the loop is chaotic there (F-17). This module
measures three replacement checks and their power. Nothing here runs on the B70; a later window would run only the
"device" half of whichever check is chosen.
  (a) cloud   : end to end at (40, 3). The device passes if each tensor lies inside the envelope of a cloud of CPU runs
                with B70-sized static weight jitter (finite members only).
  (b) e2e     : end to end at (12, 1), element by element. The bar comes from a jitter cloud at (12, 1).
  (c) steps   : every chained step separately, at (12, 1) and (40, 3). The recorded CPU fp32 state going into each step and
                the step's recorded output cotangent are given to the device. The step's output and its vector-Jacobian
                product (VJP) are compared with the CPU's for the same inputs. Nothing compounds, so the bar comes from
                one-step jitter noise.
A step = one Role.forward call: a prefill, a latent thought, a hand-off block or the answer prefix. It includes the
link that made its input embeddings (R_in, R_out_sr or R_out_rs), so the VJP covers that link's parameters. The loss
(lm_head and CE) is a final step of its own.

Jitter: every nn.Linear weight (base and links) is multiplied once by (1 + SIGMA * N(0, 1)), the same draw as
r2_stage0's noise phase. SIGMA = 5e-7 matches the B70's measured fp32 linear error (r2-fp32-kernels: 8.1e-7 against
float64, CPU 2.5e-7). It is static, so a checkpoint recompute sees the same weights. It is a proxy: a device's kernels
round differently per op, and the backward kernels are not jittered.

Injected errors for the power test (a CPU "device"): attention scaling x (1 + 1e-3), x (1 + 1e-5), and the decomposed
softmax computed in bf16. Each is registered as an attention function together with its causal-mask builder (F-15).

Phases (each one process, one ledger entry, artifacts under ~/clearsynapse-run/stage0/redesign/):
  e2e    --cell C [--eps E] --variants ref,seed:0,...,inject:NAME [--trunc K]
         One episode and backward per variant. The model is jittered in place and restored between variants.
         --trunc K: backpropagation reaches only the last K Role.forward steps before the answer step (thoughts and
         hand-off blocks alike; the inputs of earlier steps are detached, including the link outputs feeding them):
         truncated BPTT.
  record --cell C       the reference chain: the state into every step, its outputs and its output cotangents.
  steps  --cell C --variants seed:S,inject:NAME,...
         One-step pass: per step, the CPU reference one-step and each variant one-step, with metrics. A seed variant
         uses a second, jittered copy of the model.
  bars   writes bars.json (the (b) and (c) bars and the (a) cloud envelope) from the jitter runs. It runs before any
         injection or control is evaluated.
  power  evaluates the controls and injections under (a), (b) and (c); truncation direction agreement (C); card-time
         estimates (D).
"""
import argparse
import contextlib
import gc
import hashlib
import json
import math
import time

import torch
import torch.nn.functional as F

import common as C  # first: under CLEARSYNAPSE_DEVICE=cpu it must stub torch.xpu before transformers asks for the card
from transformers import AttentionInterface  # noqa: E402,I001
from transformers.masking_utils import AttentionMaskInterface, eager_mask  # noqa: E402
from transformers.models.granite.modeling_granite import GraniteRMSNorm, repeat_kv  # noqa: E402
import rounds
import xpu_attn
from clearsynapse import paths
from r2_stage0 import ATTN, BLOCK, OUT as S0, build, compare, run
from rounds import Role

OUT = paths.run_dir() / "stage0" / "redesign"
SIGMA = 5e-7
CELLS = {"12x1": (12, 1), "40x3": (40, 3)}
BAR_MARGIN = 10.0  # bars are 10x the largest jitter deviation seen, per tensor (and per step for (c))


# ---- injected errors ------------------------------------------------------------------------------------------------
def _attn(scale_mult=1.0, sm_dtype=None):
    def attn(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
        k = repeat_kv(key, module.num_key_value_groups); v = repeat_kv(value, module.num_key_value_groups)
        w = torch.matmul(query, k.transpose(2, 3)) * (scaling * scale_mult)
        if attention_mask is not None:
            w = w + attention_mask
        if sm_dtype is None:
            w = xpu_attn._softmax_fp32(w)
        else:
            x = w.to(sm_dtype); e = (x - x.detach().amax(-1, keepdim=True)).exp(); w = (e / e.sum(-1, keepdim=True)).float()
        w = w.to(query.dtype)
        return torch.matmul(w, v).transpose(1, 2).contiguous(), w
    return attn


INJECT = {"copy": _attn(), "scale1e-3": _attn(1 + 1e-3), "scale1e-5": _attn(1 + 1e-5), "bf16softmax": _attn(sm_dtype=torch.bfloat16)}
for _n, _f in INJECT.items():
    AttentionInterface.register(f"inj_{_n}", _f); AttentionMaskInterface.register(f"inj_{_n}", eager_mask)


@contextlib.contextmanager
def _patched(mods, wrap):
    """Instance-level forward override of each module in mods, removed exactly on exit. No weight is touched, so a
    reference pass between two injected passes on the same model runs the unpatched model."""
    assert not any("forward" in m.__dict__ for m in mods), "already patched: nesting would drop the outer patch on exit"
    for m in mods:
        m.forward = wrap(m, type(m).forward.__get__(m))
    try:
        yield
    finally:
        for m in mods:
            del m.forward


def _bf16(t):
    return t.to(torch.bfloat16).to(t.dtype)


def _norms(model):
    return [m for m in model.modules() if isinstance(m, GraniteRMSNorm)]


MODULE_INJECT = {  # errors outside attention (architect, 2026-12-22): committed before any is run, never tuned after
    # every layer's MLP down projection as a bf16 GEMM (inputs, weight and output rounded to bf16; fp32 accumulation)
    "mlpbf16": lambda model: _patched([l.mlp.down_proj for l in model.model.layers],
                                      lambda m, f: lambda x: _bf16(F.linear(_bf16(x), _bf16(m.weight), None if m.bias is None else _bf16(m.bias)))),
    "rmsw1e-3": lambda model: _patched(_norms(model), lambda m, f: lambda x: f(x) * (1 + 1e-3)),  # every RMSNorm weight x (1 + 1e-3)
    "modcopy": lambda model: _patched(_norms(model), lambda m, f: lambda x: f(x)),  # control: the same patch path, identity
}


def injected(model, v):
    """The context for variant v: a module injection's patch, or nothing (reference, jitter seeds and attention
    injections, which are chosen with set_attn_implementation)."""
    name = v[7:] if v.startswith("inject:") else None
    return MODULE_INJECT[name](model) if name in MODULE_INJECT else contextlib.nullcontext()


def attn_for(v):
    name = v[7:] if v.startswith("inject:") else None
    return f"inj_{name}" if name in INJECT else ATTN


# ---- jitter -----------------------------------------------------------------------------------------------------------
def jitter(model, links, seed, sigma=SIGMA):
    """Static multiplicative weight jitter, in place, on every nn.Linear of model and links (r2_stage0 noise's draw).
    Not undone: a jittered model is reloaded (a copy of the weights would double memory)."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for m in [m for m in [*model.modules(), *links.modules()] if isinstance(m, torch.nn.Linear)]:
            m.weight.mul_(1 + sigma * torch.randn(m.weight.shape, generator=g, dtype=m.weight.dtype))


def n_steps(m, r):
    """Role.forward calls in one episode: 2 prefills, per round m + 1 + m (+1 round hand-off from round 2), the answer."""
    return 2 + r * (2 * m + 1) + (r - 1) + 1


# ---- instrumentation: truncation and recording, through rounds.checkpoint --------------------------------------------
class Instrument:
    """Patches rounds.checkpoint (every ckpt-mode Role.forward goes through it) and the three link methods of `links`.
    cutoff: steps with index < cutoff get detached inputs (truncated BPTT). record: keep every step's inputs and outputs,
    and hook its outputs for the cotangents."""

    def __init__(self, model, links, cutoff=None, record=False):
        self.model, self.links, self.cutoff, self.record = model, links, cutoff, record
        self.i, self.pending, self.steps, self.lm = 0, None, [], []

    def __enter__(self):
        self.real = rounds.checkpoint; rounds.checkpoint = self.ck
        for name in ("inner", "out_sr", "out_rs"):
            f = getattr(self.links, name)

            def g(x, f=f, name=name):
                y = f(x); self.pending = (name, x, y); return y
            object.__setattr__(self.links, name, g)
        if self.record:
            self.hook = self.model.lm_head.register_forward_hook(self._lm)
        return self

    def __exit__(self, *exc):
        rounds.checkpoint = self.real
        for name in ("inner", "out_sr", "out_rs"):
            object.__delattr__(self.links, name)
        if self.record:
            self.hook.remove()

    def _lm(self, mod, inp, out):
        hs = inp[0]; rec = {"hs": hs.detach().clone(), "g": None}
        if hs.requires_grad:
            hs.register_hook(lambda g, rec=rec: rec.__setitem__("g", g.detach().clone()))
        self.lm.append(rec)

    def ck(self, fn, embeds, *flat, use_reentrant=False):
        i = self.i; self.i += 1
        link = self.pending if (self.pending is not None and self.pending[2] is embeds) else None
        self.pending = None
        if self.cutoff is not None and i < self.cutoff:
            embeds, flat = embeds.detach(), [t.detach() for t in flat]
        out = self.real(fn, embeds, *flat, use_reentrant=use_reentrant)
        if self.record:
            L = fn.__self__.L; n = len(flat) // (2 * L) if flat else 0
            rec = {"i": i, "role": fn.__self__.name, "link": link[0] if link else None,
                   "x": (link[1] if link else embeds).detach().clone(), "prefix_len": sum(t.shape[-2] for t in flat[:n]) if n else 0,
                   "out": [t.detach().clone() for t in out], "g": [None] * len(out)}
            for j, t in enumerate(out):
                if t.requires_grad:
                    t.register_hook(lambda g, rec=rec, j=j: rec["g"].__setitem__(j, g.detach().clone()))
            self.steps.append(rec)
        return out


# ---- one step ---------------------------------------------------------------------------------------------------------
LINK_PARAMS = {"inner": "r_in", "out_sr": "r_out_sr", "out_rs": "r_out_rs"}


def prefixes(steps):
    """The K/V prefix going into each step: the concatenation of the same role's earlier step outputs, per layer."""
    hist, pre = {"sender": [], "receiver": []}, []
    for st in steps:
        h = hist[st["role"]]
        pre.append(None if not h else [torch.cat([o[j] for o in h], -2) for j in range(1, len(st["out"]))])
        assert (0 if not h else pre[-1][0].shape[-2]) == st["prefix_len"], "prefix length mismatch"
        h.append(st["out"])
    return pre


def one_step(model, links, st, prefix):
    """The step's outputs and its VJP for the recorded cotangent. Returns flat vectors."""
    role = Role(st["role"], model, "ckpt")
    if st["link"]:
        x = st["x"].clone().requires_grad_(True); e = getattr(type(links), st["link"])(links, x).to(model.dtype)
        params = list(getattr(links, LINK_PARAMS[st["link"]]).parameters())
    else:
        x, e, params = None, st["x"], []
    flat = [t.clone().requires_grad_(True) for t in prefix] if prefix is not None else []
    outs = role._run(e, *flat)
    r = {"out_h": outs[0].detach().flatten(), "out_kv": torch.cat([t.detach().flatten() for t in outs[1:]])}
    if any(g is not None for g in st["g"]):
        ins = ([x] if x is not None else []) + flat + params
        gos = [g if g is not None else torch.zeros_like(o) for g, o in zip(st["g"], outs)]
        gr = torch.autograd.grad(outs, ins, gos, allow_unused=True)
        gr = [torch.zeros_like(t) if g is None else g for g, t in zip(gr, ins)]
        k = 0
        if x is not None:
            r["vjp_x"] = gr[0].flatten(); k = 1
        if flat:
            r["vjp_prefix"] = torch.cat([g.flatten() for g in gr[k:k + len(flat)]])
        if params:
            r["vjp_params"] = torch.cat([g.flatten() for g in gr[k + len(flat):]])
    return r


def loss_step(model, lm, y):
    hs = lm["hs"].clone().requires_grad_(True)
    loss = F.cross_entropy((model.lm_head(hs) / model.config.logits_scaling)[0].float(), y[0])
    (g,) = torch.autograd.grad(loss, hs)
    return {"out_loss": loss.detach().reshape(1), "vjp_hs": g.flatten()}


def metric(x, r):
    x, r = x.double(), r.double(); nx, nr = float(x.norm()), float(r.norm())
    if not (math.isfinite(nx) and bool(torch.isfinite(x).all())):
        return {"rel": None, "cos": None, "finite": False}
    if not (math.isfinite(nr) and bool(torch.isfinite(r).all())):
        return {"rel": None, "cos": None, "finite": True, "reference_finite": False}
    rel = float((x - r).norm()) / nr if nr > 0 else (0.0 if nx == 0 else math.inf)
    cos = float(torch.dot(x, r) / (nx * nr)) if nx > 0 and nr > 0 and x.numel() > 1 else None
    return {"rel": rel, "cos": cos, "finite": True}


# ---- phases -----------------------------------------------------------------------------------------------------------
SCALE = TOK = None


def setup(eps):
    """A fresh fp32 model and links (deterministic: build() reseeds). One RMS calibration for every cell, as stage 0."""
    global SCALE, TOK
    torch.set_num_threads(16)
    if SCALE is None:
        SCALE = torch.load(S0 / "cpu-t16.pt")["scale"]
    TOK, model = C.load("cpu", "fp32"); model.set_attn_implementation(ATTN)
    it, scale, full, masked, y, L = build(TOK, model, SCALE, eps)
    OUT.mkdir(parents=True, exist_ok=True)
    return model, full, masked, y, L


def variants(s):
    return [v for v in s.split(",") if v]


def phase_e2e(a):
    cell = CELLS[a.cell]; cutoff = None if a.trunc is None else n_steps(*cell) - 1 - a.trunc
    rows, model, dirty = {}, None, True
    for v in variants(a.variants):
        if dirty:  # drop every reference to the jittered model first (the Instrument holds one): two models overrun 32G
            ins = r = None; del model; gc.collect(); model, full, masked, y, L = setup(a.eps); dirty = False
        else:
            _, full, masked, y, L = (None, *build(TOK, model, SCALE, a.eps)[2:])
        model.set_attn_implementation(ATTN)
        if v.startswith("seed:"):
            jitter(model, L, int(v[5:])); dirty = True
        else:
            model.set_attn_implementation(attn_for(v))
        t0 = time.time()
        with Instrument(model, L, cutoff=cutoff) as ins:
            with injected(model, v):
                r = run(model, L, full, masked, y, "cpu", cell=cell)
        assert ins.i == n_steps(*cell), (ins.i, n_steps(*cell))
        r["secs"] = round(time.time() - t0, 1)
        tag = f"e2e-{a.cell}-eps{a.eps:g}-{v.replace(':', '')}" + ("" if a.trunc is None else f"-k{a.trunc}")
        torch.save(r, OUT / f"{tag}.pt")
        gn = {n: float(g.norm()) for n, g in r["grads"].items()}
        rows[v] = {"artifact": f"{tag}.pt", "loss": float(r["loss"]), "secs": r["secs"], "nonfinite_hops": len(r["nonfinite_hops"]),
                   "grad_norm_global": math.sqrt(sum(x * x for x in gn.values())), "grad_norms": gn}
        print(v, rows[v]["loss"], rows[v]["grad_norm_global"], rows[v]["secs"], flush=True)
    C.ledger("s0-redesign-e2e", {"cell": a.cell, "eps": a.eps, "trunc": a.trunc, "cutoff": cutoff, "sigma": SIGMA, "attn": ATTN,
                                 "dtype": "fp32", "device": "cpu", "threads": 16, "block": BLOCK, "variants": a.variants,
                                 "links": f"identity + {a.eps} * N(0,1) (gen seed 1)"}, rows)


def phase_record(a):
    cell = CELLS[a.cell]; model, full, masked, y, L = setup(1e-3)
    t0 = time.time()
    with Instrument(model, L, record=True) as ins:
        r = run(model, L, full, masked, y, "cpu", cell=cell)
    assert ins.i == n_steps(*cell) and len(ins.lm) == 2
    steps, lm = ins.steps, ins.lm[-1]
    pre = prefixes(steps)  # asserts every prefix length against what the chain passed
    torch.save({"steps": steps, "lm": lm, "y": y, "loss": r["loss"]}, OUT / f"steps-{a.cell}.pt")
    # sanity: the one-step recomputation of the recorded chain equals the chain (same code path, no compounding)
    model.set_attn_implementation(ATTN)
    chk = [metric(one_step(model, L, steps[k], pre[k])["out_h"], steps[k]["out"][0].flatten())["rel"] for k in (2, len(steps) // 2, len(steps) - 1)]
    bad = [st["i"] for st in steps if any(g is not None and not bool(torch.isfinite(g).all()) for g in st["g"])]
    C.ledger("s0-redesign-record", {"cell": a.cell, "attn": ATTN, "dtype": "fp32", "device": "cpu", "threads": 16, "links": "identity + 0.001 * N(0,1) (gen seed 1)"},
             {"steps": len(steps), "with_cotangent": sum(any(g is not None for g in s["g"]) for s in steps), "loss": float(r["loss"]),
              "nonfinite_cotangent_steps": bad, "lm_cotangent_finite": bool(torch.isfinite(lm["g"]).all()) if lm["g"] is not None else None,
              "secs": round(time.time() - t0, 1), "onestep_vs_chain_rel_out_h": chk, "artifact": f"steps-{a.cell}.pt"})


def phase_steps(a):
    model, full, masked, y, L = setup(1e-3)
    rec = torch.load(OUT / f"steps-{a.cell}.pt"); steps, pre = rec["steps"], prefixes(rec["steps"])
    rec_sha = sha_file(OUT / f"steps-{a.cell}.pt")
    vs = variants(a.variants); seeds = [int(v[5:]) for v in vs if v.startswith("seed:")]
    assert len(seeds) <= 1, "one jittered copy per process"
    if seeds:  # a second, jittered copy of the model and links
        _, model_j = C.load("cpu", "fp32"); model_j.set_attn_implementation(ATTN)
        Lj = build(TOK, model_j, SCALE, 1e-3)[5]; jitter(model_j, Lj, seeds[0])
    res = {v: [] for v in vs}; t0 = time.time()
    for k, st in enumerate(steps + [None]):
        model.set_attn_implementation(ATTN)
        ref = one_step(model, L, st, pre[k]) if st else loss_step(model, rec["lm"], rec["y"])
        for v in vs:
            if v.startswith("seed:"):
                m, l = model_j, Lj
            else:
                m, l = model, L; m.set_attn_implementation(attn_for(v))
            with injected(m, v):
                out = one_step(m, l, st, pre[k]) if st else loss_step(m, rec["lm"], rec["y"])
            res[v].append({"i": k, "role": st["role"] if st else "loss", "link": st["link"] if st else None,
                           "m": {key: metric(out[key], ref[key]) for key in ref}})
        if k % 20 == 0:
            print(k, round(time.time() - t0, 1), flush=True)
    for v in vs:
        torch.save(res[v], OUT / f"steppass-{a.cell}-{v.replace(':', '')}.pt")
    C.ledger("s0-redesign-steps", {"cell": a.cell, "variants": a.variants, "sigma": SIGMA, "attn": ATTN, "dtype": "fp32", "device": "cpu", "threads": 16},
             {"steps": len(steps) + 1, "secs": round(time.time() - t0, 1), "record_sha256": rec_sha, "artifacts": [f"steppass-{a.cell}-{v.replace(':', '')}.pt" for v in vs],
              "worst_rel": {v: max((x["rel"] for s in res[v] for x in s["m"].values() if x["rel"] is not None), default=None) for v in vs}})


def sha_file(f):
    h = hashlib.sha256()
    with open(f, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def phase_verify(a):
    """Ties the one-step VJPs back to the chain: the link-parameter VJPs of every step, summed per link, must equal the
    episode's link gradient (run() on the same inputs). The chain's cotangents are what the record holds."""
    cell = CELLS[a.cell]; model, full, masked, y, L = setup(1e-3)
    r = run(model, L, full, masked, y, "cpu", cell=cell)
    rec = torch.load(OUT / f"steps-{a.cell}.pt"); steps, pre = rec["steps"], prefixes(rec["steps"])
    acc = {k: None for k in LINK_PARAMS.values()}
    for k, st in enumerate(steps):
        if st["link"] and any(g is not None for g in st["g"]):
            v = one_step(model, L, st, pre[k])["vjp_params"].double(); name = LINK_PARAMS[st["link"]]
            acc[name] = v if acc[name] is None else acc[name] + v
    out = {}
    for name, v in acc.items():
        g = torch.cat([t.flatten() for n, t in r["grads"].items() if n.startswith(name + ".")])
        out[name] = {"chain_grad_norm": float(g.norm()), **(metric(v, g) if v is not None else {"rel": None, "note": "no step"})}
    C.ledger("s0-redesign-verify", {"cell": a.cell, "attn": ATTN, "dtype": "fp32", "device": "cpu", "threads": 16,
                                    "record_sha256": sha_file(OUT / f"steps-{a.cell}.pt")}, {"links": out, "loss": float(r["loss"])})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["e2e", "record", "steps", "verify", "bars", "power", "judge"])
    ap.add_argument("--cell", choices=list(CELLS)); ap.add_argument("--eps", type=float, default=1e-3)
    ap.add_argument("--variants", default="ref"); ap.add_argument("--trunc", type=int, default=None)
    a = ap.parse_args()
    import s0_analysis
    {"e2e": phase_e2e, "record": phase_record, "steps": phase_steps, "verify": phase_verify, "bars": s0_analysis.phase_bars, "power": s0_analysis.phase_power,
     "judge": s0_analysis.phase_judge}[a.phase](a)


if __name__ == "__main__":
    C.guarded("s0-redesign", main)
