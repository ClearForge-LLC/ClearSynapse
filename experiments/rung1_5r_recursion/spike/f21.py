"""SYN-WO-1000 F-21 (architect, 2026-12-22): is the link gradient's direction reproducible, and is it useful, as the links
leave identity? CPU only, a measurement: nothing trained here is kept, and ROUND-SPEC §1's schedule is not changed.
Items: gradients on the stage 0 item (r2_stage0.build) unless stated; trajectories train on synth_items(1, n); held-out
losses on synth_items(2, 4). These are held-out synthetic items, not the work order's dev split (not committed yet).
Jitter is s0_redesign's B70-sized static weight jitter (sigma 5e-7) unless stated.

Phases
  traj    --cell C --opt adamw|sgd --lr LR --steps N [--eval-every 5] [--jitter-seed S]
          From identity links, N optimizer steps, one clipped episode each (stabilizer.backward). Saves the link state
          before every step and after the last (OUTF/traj-<tag>/), and the held-out loss every eval-every steps. Ends with
          a free-running decode of the held-out items with the trained links and with the start links (state-0), under
          the run's own model. --jitter-seed S: the model and the start links are jittered once, before step 0, exactly
          as s0_redesign.jitter(model, links, S) (option A's replicates); the tag gets "-jS". Without it, unchanged.
  probe   --tag TAG [--seeds 3] [--states K,...]
          (--states: only those saved states.) For the clean model and each jitter seed (the model loaded and jittered once per seed), the link gradient at
          every saved state of trajectory TAG on the stage 0 item. Per state and link: pairwise cosines, sign flips,
          norm spread, and the distance from identity.
  useful  --eps E,... [--c 0.1,1]
          At each point of the identity + eps * N(0,1) line (12, 1): steps of size c / |g| along six directions (the full
          gradient of the clean model and of jitter seed 0, the truncated (K = 13) gradient of both, -g, and a random
          direction), each evaluated on the stage 0 item and the held-out items under the clean model and jitter seeds
          1 and 2. Reports the loss change against the first-order prediction and against the jitter-only spread.
  growth  --cell C --eps E,... [--dtype fp32|fp64] [--delta D] [--m M --rounds R] [--nonexpanding] [--state FILE,...]
          Forward only: the relative difference at every hop between a run and the same run with the first inner-link
          output perturbed by delta (relative, a fixed random direction). Per-step growth = the ratio between hops.
          --nonexpanding divides the inner link's output by max(1, its Jacobian's spectral norm relative to the fixed
          scale), so the link cannot expand. --state: the links of saved trajectory states instead of the eps line
          (sha256 recorded), to tell agreement from links that have collapsed and ignore their input.
  radius  (no model) the reproducibility radius along the identity + eps * N(0,1) line, from s0_redesign's saved e2e
          gradients at both cells: per link and line point, the jitter seeds' pairwise cosines and the distance from
          identity; the radius is bracketed between the last point whose median pairwise seed cosine is >= RADIUS_COS
          and the first below it (rule fixed before the results were read).
  plain   (architect, measurement for B) the frozen model alone, no latent episode: greedy decode (DECODE_MAX new
          tokens, eos, common.first_int == gold) of option A's 32 decode items and the 4 held-out items, from the pinned
          prefill ("cot", the episode's template) of the full question, and of the masked question (mask_q: how the
          episode's receiver starts). The clean model, no jitter. --mode direct: the fenced prefill's answer-only
          template, the one fix allowed by the architect's decision 1 (FEEDBACK).
  astop   --traj RUN_ID,... --probe RUN_ID,... --growth RUN_ID,...
          (no model) Option A's stop rules (FEEDBACK, F-21 section 6; architect ruling), evaluated on the replicates'
          ledgers named by run id and written into this run's ledger. Fixed before any replicate ran: see stop_rules.
  fp64    --eps E,... [--sigmas 5e-7,6e-8,1e-12] [--seeds 3]
          (12, 1) end to end in float64 (every hard fp32 cast lifted: Tensor.float on float64 tensors, Granite's RMSNorm;
          RoPE's cos/sin stay fp32-computed constants of position): the reference, and jitter at each sigma.
"""
import argparse
import contextlib
import gc
import hashlib
import itertools
import json
import math
import shutil
import statistics
import time

from pathlib import Path

import torch
import torch.nn.functional as F

import common as C
import stabilizer as S
import xpu_attn  # noqa: F401 - registers "eager_decomposed"
from clearsynapse import paths
from r2_stage0 import ATTN, BLOCK, OUT as S0, build, run
from rounds import Links, episode
from s0_redesign import CELLS, OUT as RD, SIGMA, Instrument, jitter, n_steps

DECODE_MAX = 8  # q5_capture's MAXANS: the answer is a short number
DECODE_N = 32  # option A's decode set (architect ruling): synth_items(3, 32), held out from training and the eval items

OUTF = paths.run_dir() / "f21"
LINKS = ("r_in", "r_out_sr", "r_out_rs")
D, SCALE = 2048, None  # Granite 3.3 2B's hidden size


def scale():
    global SCALE
    if SCALE is None:
        SCALE = torch.load(S0 / "cpu-t16.pt")["scale"]
    return SCALE


def load(dtype=torch.float32):
    gc.collect(); torch.set_num_threads(16)
    tok = C.AutoTokenizer.from_pretrained(paths.model_id(), revision=paths.model_revision())
    model = C.AutoModelForCausalLM.from_pretrained(paths.model_id(), revision=paths.model_revision(), dtype=dtype).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    model.set_attn_implementation(ATTN)
    return tok, model


def ids(tok, it):
    full = C.prefill_ids(tok, it["q"], "cot", "cpu"); masked = C.prefill_ids(tok, C.mask_q(it["q"]), "cot", "cpu")
    return full, masked, tok(" " + it["gold"], return_tensors="pt", add_special_tokens=False).input_ids


def per_link(named):
    return {l: torch.cat([t.detach().flatten().double() for n, t in named.items() if n.startswith(l + ".")]) for l in LINKS}


def agreement(vs):
    """One link's gradients from several runs: pairwise cosines (min, median, |cos| min, sign flips), norm spread."""
    if not all(bool(torch.isfinite(v).all()) for v in vs):
        return {"finite": False}
    ns = [float(v.norm()) for v in vs]
    if min(ns) == 0:
        return None  # no gradient reaches this link (r = 1: R_out_rs)
    cs = [float(torch.dot(x, y)) / (float(x.norm()) * float(y.norm())) for x, y in itertools.combinations(vs, 2)]
    return {"n_runs": len(vs), "pairs": len(cs), "cos_min": min(cs), "cos_median": statistics.median(cs),
            "abs_cos_min": min(abs(c) for c in cs), "negative_pairs": sum(c < 0 for c in cs), "norm_max_over_min": max(ns) / min(ns)}


def distance(L, L0):
    p0 = dict(L0.named_parameters()); out = {}
    for l in LINKS:
        ps = [(p, p0[n]) for n, p in L.named_parameters() if n.startswith(l + ".")]
        d2 = sum(float((p.detach().double() - q.detach().double()).pow(2).sum()) for p, q in ps); n = sum(p.numel() for p, _ in ps)
        out[l] = {"frobenius": math.sqrt(d2), "rms_per_element": math.sqrt(d2 / n)}
    return out


def _links(model, eps, d=None):
    """build()'s links without its tokenizer work: Links(seed 0) + eps * N(0,1) (generator seed 1)."""
    torch.manual_seed(0); L = Links(d or D, scale())
    g = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for p in L.parameters():
            p.add_(eps * torch.randn(p.shape, generator=g))
    return L


def held_out_loss(model, L, tok, cell, items):
    with torch.no_grad():
        return [float(episode(model, L, *ids(tok, it)[:2], *cell, mode="ckpt", y_ids=ids(tok, it)[2], block=BLOCK)["loss"]) for it in items]


def jitter_model(model, seed, sigma=SIGMA):
    """s0_redesign.jitter split in two: the model's nn.Linear layers now, and the generator state from which the links'
    draws continue (jitter_links), so a model jittered once can be paired with many link states exactly as jitter()."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for m in [m for m in model.modules() if isinstance(m, torch.nn.Linear)]:
            m.weight.mul_(1 + sigma * torch.randn(m.weight.shape, generator=g, dtype=m.weight.dtype))
    return g.get_state()


def jitter_links(L, state, sigma=SIGMA):
    g = torch.Generator(); g.set_state(state)
    with torch.no_grad():
        for m in [m for m in L.modules() if isinstance(m, torch.nn.Linear)]:
            m.weight.mul_(1 + sigma * torch.randn(m.weight.shape, generator=g, dtype=m.weight.dtype))


# ---- traj and probe -----------------------------------------------------------------------------------------------------
def tag_of(a):
    return f"{a.cell}-{a.opt}-{a.lr:g}-n{a.steps}" + ("" if getattr(a, "jitter_seed", None) is None else f"-j{a.jitter_seed}")


def start_links(model, seed):
    """Option A's replicate start: identity links, and with a seed the model and the links jittered once, as
    s0_redesign.jitter(model, links, seed) (the split form, equal to it: test_split_jitter_equals_jitter)."""
    L = _links(model, 0.0)
    if seed is not None:
        jitter_links(L, jitter_model(model, seed))
    return L


def decode_set(train, held, n=DECODE_N):
    """synth_items(3, n), asserted to share no question text with the training items or the held-out eval items."""
    items = C.synth_items(3, n); seen = {it["q"] for it in train} | {it["q"] for it in held}
    clash = [it["id"] for it in items if it["q"] in seen]
    assert not clash, f"decode items overlap training or held-out items: {clash}"
    return items


def identical_texts(dec):
    """Report only: the largest number of decoded texts that are identical, and how many distinct texts there are."""
    texts = [x["text"] for x in dec]
    return {"largest_identical_group": max(texts.count(t) for t in set(texts)) if texts else 0, "distinct": len(set(texts)), "n": len(texts)}


def decode_items(model, L, tok, cell, items):
    """Free-running greedy decode after the episode (rounds.episode, decode_max = DECODE_MAX, the tokenizer's eos),
    scored by the first integer (C.first_int, June's scorer) against gold."""
    out = []
    with torch.no_grad():
        for it in items:
            full, masked, _ = ids(tok, it)
            o = episode(model, L, full, masked, *cell, mode="ckpt", decode_max=DECODE_MAX, eos=tok.eos_token_id, block=BLOCK)
            text = tok.decode(o["decoded_ids"])
            out.append({"id": it["id"], "gold": it["gold"], "text": text, "correct": C.first_int(text) == it["gold"]})
    return out


def phase_traj(a):
    cell = CELLS[a.cell]; tok, model = load(); L = start_links(model, a.jitter_seed); L0 = _links(model, 0.0)
    opt = torch.optim.AdamW(L.parameters(), lr=a.lr) if a.opt == "adamw" else torch.optim.SGD(L.parameters(), lr=a.lr)
    items, evals = C.synth_items(1, a.steps), C.synth_items(2, 4); dset = decode_set(items, evals)
    d = OUTF / f"traj-{tag_of(a)}"; d.mkdir(parents=True, exist_ok=True)
    config = {"kind": "training", "measurement": "F-21 trajectory (not kept; states saved for the probe)", "tag": tag_of(a), "cell": a.cell,
              "opt": a.opt, "lr": a.lr, "decode_items": [it["id"] for it in dset],
              "optimizer": f"{a.opt} lr {a.lr}" + (" (torch defaults: weight_decay 0.01)" if a.opt == "adamw" else " (no momentum)"),
              "clip": S.CLIP, "accum": 1, "steps": a.steps, "items": "synth_items(1, steps)", "eval_items": [it["id"] for it in evals],
              "eval_every": a.eval_every, "links": "identity (W2 = 0, W3 = I)", "jitter_seed": a.jitter_seed, "sigma": SIGMA if a.jitter_seed is not None else None,
              "jitter": "model and start links, once before step 0 (s0_redesign.jitter)" if a.jitter_seed is not None else None,
              "decode": {"items": "eval_items (decode) and decode_items (decode32)", "max_new": DECODE_MAX, "eos": "tokenizer eos", "scorer": "common.first_int == gold",
                         "links": ["trained (last state)", "start (state-0)"], "model": "this run's own"},
              "distance_from": "identity, unjittered", "attn": ATTN, "dtype": "fp32", "device": "cpu", "threads": 16,
              "block": BLOCK, "scale": scale(), "states": str(d)}
    recs, evs, status = [], [], "completed"
    try:
        for k in range(a.steps + 1):
            torch.save(L.state_dict(), d / f"state-{k}.pt")
            if k % a.eval_every == 0 or k == a.steps:
                ls = held_out_loss(model, L, tok, cell, evals)
                evs.append({"step": k, "held_out_loss_mean": statistics.mean(ls), "held_out_losses": ls, "distance": distance(L, L0)})
                print("eval", k, round(evs[-1]["held_out_loss_mean"], 4), flush=True)
            if k == a.steps:
                break
            t0 = time.time(); full, masked, y = ids(tok, items[k]); hops = S.HopNorms()
            rec = S.backward(episode(model, L, full, masked, *cell, mode="ckpt", cap=hops, y_ids=y, block=BLOCK)["loss"], L, hops)
            opt.step(); opt.zero_grad(set_to_none=True)
            rec.update(step=k, item=items[k]["id"], distance_after=distance(L, L0), secs=round(time.time() - t0, 1)); recs.append(rec)
            print(k, round(rec["loss"], 4), f"{rec['grad_norm']:.3g}", {l: round(v["frobenius"], 4) for l, v in rec["distance_after"].items()}, flush=True)
    except S.NonFiniteStop as e:  # recorded, never skipped
        recs.append({"step": k, **e.record}); status = "stopped-nonfinite"
    finite = all(bool(torch.isfinite(p).all()) for p in L.parameters()); dec = None
    if status == "completed" and finite:
        L_start = _links(model, 0.0); L_start.load_state_dict(torch.load(d / "state-0.pt"))
        dec = {"trained": decode_items(model, L, tok, cell, evals), "start": decode_items(model, L_start, tok, cell, evals)}
        dec32 = {"trained": decode_items(model, L, tok, cell, dset), "start": decode_items(model, L_start, tok, cell, dset)}
        for k, v in dec32.items():
            print("decode32", k, sum(x["correct"] for x in v), identical_texts(v), flush=True)
    else:
        dec32 = None
    C.ledger("f21-traj", config, {"status": status, "steps": recs, "evals": evs, "params_finite": finite, "decode": dec,
                                  "decode32": dec32}, status=status)


def phase_probe(a):
    d = OUTF / f"traj-{a.tag}"; cell = CELLS[a.tag.split("-")[0]]
    states = sorted(d.glob("state-*.pt"), key=lambda f: int(f.stem.split("-")[1]))
    if a.states:
        want = [int(k) for k in a.states.split(",")]; states = [f for f in states if int(f.stem.split("-")[1]) in want]
        assert [int(f.stem.split("-")[1]) for f in states] == sorted(want), f"missing states: {want}"
    tmp = OUTF / f"probe-{a.tag}"; tmp.mkdir(parents=True, exist_ok=True)
    runs = ["clean"] + [f"seed:{s}" for s in range(a.seeds)]; t0 = time.time()
    for v in runs:
        tok, model = load(); _, _, full, masked, y, _ = build(tok, model, scale(), 0.0)
        gst = jitter_model(model, int(v[5:])) if v != "clean" else None
        for f in states:
            L = _links(model, 0.0); L.load_state_dict(torch.load(f))
            if gst is not None:
                jitter_links(L, gst)
            r = run(model, L, full, masked, y, "cpu", cell=cell)
            torch.save({l: t.float() for l, t in per_link(r["grads"]).items()} | {"loss": float(r["loss"])}, tmp / f"{v.replace(':', '')}-{f.stem}.pt")
        del model
        print(v, round(time.time() - t0), flush=True)
    L0 = _links(None, 0.0); rows = []
    for f in states:
        gs = [torch.load(tmp / f"{v.replace(':', '')}-{f.stem}.pt") for v in runs]
        L = _links(None, 0.0); L.load_state_dict(torch.load(f))
        rows.append({"state": int(f.stem.split("-")[1]), "distance": distance(L, L0), "losses": [g["loss"] for g in gs],
                     "agreement": {l: agreement([g[l].double() for g in gs]) for l in LINKS}})
    C.ledger("f21-probe", {"tag": a.tag, "states": a.states or "all", "item": "stage 0 item (r2_stage0.build)", "runs": runs, "sigma": SIGMA, "attn": ATTN,
                           "dtype": "fp32", "device": "cpu", "threads": 16}, {"states": rows, "secs": round(time.time() - t0)})
    shutil.rmtree(tmp)


# ---- useful -------------------------------------------------------------------------------------------------------------
def unit(v):
    return v / v.norm()


def phase_useful(a):
    cell = CELLS["12x1"]; cs = [float(c) for c in a.c.split(",")]
    plan = {}
    for eps in [float(e) for e in a.eps.split(",")]:
        g = {v: per_link(torch.load(RD / f"e2e-12x1-eps{eps:g}-{v}.pt")["grads"]) for v in ("ref", "seed0")}
        t = {v: per_link(torch.load(RD / f"e2e-12x1-eps{eps:g}-{v}-k13.pt")["grads"]) for v in ("ref", "seed0")}
        flat = lambda x: torch.cat([x[l] for l in LINKS])  # noqa: E731
        gref = flat(g["ref"]); rnd = torch.randn(gref.shape, generator=torch.Generator().manual_seed(7), dtype=torch.float64)
        dirs = {"full_ref": unit(flat(g["ref"])), "full_seed0": unit(flat(g["seed0"])), "trunc13_ref": unit(flat(t["ref"])),
                "trunc13_seed0": unit(flat(t["seed0"])), "minus_full_ref": -unit(gref), "random": unit(rnd)}
        plan[eps] = {"gnorm": float(gref.norm()), "dirs": dirs, "slope": {k: float(torch.dot(gref, d)) for k, d in dirs.items()}}
    evals = C.synth_items(2, 4); rows = {}
    for ev in ["clean", "seed:1", "seed:2"]:
        tok, model = load(); it, _, full, masked, y, _ = build(tok, model, scale(), 0.0)
        gst = jitter_model(model, int(ev[5:])) if ev != "clean" else None
        items = [it] + evals
        for eps, p in plan.items():
            L = _links(model, eps); base = [x.clone() for x in L.parameters()]
            if gst is not None:
                jitter_links(L, gst)
            shapes = [x.numel() for x in L.parameters()]

            def losses():
                return held_out_loss(model, L, tok, cell, items)
            rows.setdefault(eps, {})[ev] = {"base": losses()}
            for name, dvec in p["dirs"].items():
                for c in cs:
                    eta = c / p["gnorm"]; step = torch.split(-eta * dvec, shapes)
                    with torch.no_grad():
                        for x, b, s in zip(L.parameters(), base, step):
                            x.copy_((b.double() + s.view(b.shape)).float())
                        realized = math.sqrt(sum(float((x.double() - b.double()).pow(2).sum()) for x, b in zip(L.parameters(), base)))
                        if gst is not None:
                            jitter_links(L, gst)
                    rows[eps][ev][f"{name}@c{c:g}"] = {"losses": losses(), "eta": eta, "realized_step": realized,
                                                       "predicted_change": -eta * p["slope"][name]}
                    with torch.no_grad():
                        for x, b in zip(L.parameters(), base):
                            x.copy_(b)
                        if gst is not None:
                            jitter_links(L, gst)
            print(ev, eps, flush=True)
        del model
    out = {}
    for eps, by in rows.items():
        base = {ev: by[ev]["base"] for ev in by}
        noise = [statistics.pstdev([base[ev][i] for ev in base]) for i in range(5)]
        out[f"{eps:g}"] = {"grad_norm_ref": plan[eps]["gnorm"], "base": base, "jitter_only_loss_std_per_item": noise, "moves": {}}
        for key in by["clean"]:
            if key == "base":
                continue
            ch = {ev: [by[ev][key]["losses"][i] - base[ev][i] for i in range(5)] for ev in by}
            out[f"{eps:g}"]["moves"][key] = {
                "predicted_change": by["clean"][key]["predicted_change"], "realized_over_intended": by["clean"][key]["realized_step"] / by["clean"][key]["eta"],
                "stage0_item_change": {ev: ch[ev][0] for ev in ch}, "held_out_mean_change": {ev: statistics.mean(ch[ev][1:]) for ev in ch},
                "held_out_mean_change_avg_over_models": statistics.mean(statistics.mean(ch[ev][1:]) for ev in ch)}
    C.ledger("f21-useful", {"cell": "12x1", "eps": a.eps, "c": a.c, "eval_models": ["clean", "seed:1", "seed:2"], "items": "stage 0 item + synth_items(2, 4)",
                            "directions": "full and truncated (K = 13) gradient of the clean model (ref) and of jitter seed 0, -g, random; unit vectors; step c / |g_ref|",
                            "attn": ATTN, "dtype": "fp32", "device": "cpu"}, out)


# ---- growth -------------------------------------------------------------------------------------------------------------
class Tap:
    def __init__(self):
        self.h = []

    def tap(self, t, **kw):
        self.h.append(t.detach().flatten().double().clone())


def spectral_rel(L, h, iters=30):
    """Spectral norm of the inner link's Jacobian at h, relative to its fixed scale (identity -> 1), by power iteration."""
    f = lambda x: L.inner(x) / L.scale  # noqa: E731
    v = torch.randn(h.shape, generator=torch.Generator().manual_seed(3), dtype=h.dtype); v = v / v.norm(); s = 0.0
    for _ in range(iters):
        _, jv = torch.autograd.functional.jvp(f, h, v)
        _, u = torch.autograd.functional.vjp(f, h, jv)
        s = math.sqrt(float(u.norm())); v = u / u.norm()
    return s


@contextlib.contextmanager
def override_inner(L, fn):
    """L.inner = fn(previous inner) for the block; the previous one (a class method or an outer override) comes back."""
    prev = L.__dict__.get("inner")
    L.inner = fn(L.inner)
    try:
        yield
    finally:
        if prev is None:
            del L.inner
        else:
            L.inner = prev


def perturbed_first_inner(L, delta, seed=11):
    """Adds delta * |out| * u (u a fixed random unit vector) to the first inner-link output of the episode."""
    n = [0]

    def wrap(orig):
        def inner(h):
            out = orig(h); n[0] += 1
            if n[0] == 1 and delta:
                u = torch.randn(out.shape, generator=torch.Generator().manual_seed(seed), dtype=torch.float64).to(out.dtype)
                out = out + delta * out.norm() * u / u.norm()
            return out
        return inner
    return override_inner(L, wrap)


def nonexpanding(L, rho):
    return override_inner(L, lambda orig: lambda h: orig(h) / rho)


@contextlib.contextmanager
def fp64_casts():
    """Lifts the hard fp32 casts on float64 tensors: Tensor.float (Links, the decomposed softmax, the loss) and Granite's
    RMSNorm. RoPE's cos/sin remain fp32-computed functions of position (no state enters them)."""
    from transformers.models.granite import modeling_granite as MG
    f0, n0 = torch.Tensor.float, MG.GraniteRMSNorm.forward

    def flt(self, *a, **k):
        return self if self.dtype == torch.float64 else f0(self, *a, **k)

    def norm(self, x):
        return self.weight * (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.variance_epsilon))
    torch.Tensor.float, MG.GraniteRMSNorm.forward = flt, norm
    try:
        yield
    finally:
        torch.Tensor.float, MG.GraniteRMSNorm.forward = f0, n0


def links_from_state(model, path):
    """A saved trajectory state's links, and the file's sha256 (so the growth ledger names exactly what it measured)."""
    L = _links(model, 0.0); L.load_state_dict(torch.load(path))
    return L, hashlib.sha256(Path(path).read_bytes()).hexdigest()


def phase_growth(a):
    dt = torch.float64 if a.dtype == "fp64" else torch.float32
    cell = (a.m, a.rounds) if a.m is not None else CELLS[a.cell]
    with fp64_casts() if a.dtype == "fp64" else contextlib.nullcontext():
        tok, model = load(dt); _, _, full, masked, y, _ = build(tok, model, scale(), 0.0); out = {}
        points = [(f"{float(e):g}", float(e), None) for e in a.eps.split(",")] if not a.state else \
                 [(f, None, Path(f)) for f in a.state.split(",")]
        for key, eps, state in points:
            if state is None:
                L = _links(model, eps).to(dt); row = {}
            else:
                L, sha = links_from_state(model, state); L = L.to(dt); row = {"state_sha256": sha}
            rho = None
            ctx = contextlib.nullcontext()
            if a.nonexpanding:
                with torch.no_grad():
                    h0 = model.model(input_ids=full).last_hidden_state[0, -1].to(dt)
                rho = spectral_rel(L, h0.clone()); ctx = nonexpanding(L, max(1.0, rho))
            with ctx:
                runs = {}
                for delta in (0.0, a.delta):
                    tap = Tap()
                    with torch.no_grad(), perturbed_first_inner(L, delta):
                        episode(model, L, full, masked, *cell, mode="ckpt", cap=tap, y_ids=y, block=BLOCK)
                    runs[delta] = tap.h
            assert runs[0.0][0].dtype == torch.float64 and (a.dtype == "fp32" or model.dtype == torch.float64)
            rel = [float((x - r).norm() / r.norm()) for x, r in zip(runs[a.delta], runs[0.0])]
            ratio = [rel[i + 1] / rel[i] if rel[i] > 0 else None for i in range(len(rel) - 1)]
            m = cell[0]
            sender = rel[:m]  # the sender's first round of thoughts, in order
            ok = [sender[i + 1] / sender[i] for i in range(len(sender) - 1) if sender[i] > 0 and sender[i + 1] < 1e-2]
            row.update(rel_per_hop=rel, ratio_per_hop=ratio, rho_inner_link=rho,
                       growth_per_step_sender_round1=math.exp(statistics.mean(math.log(x) for x in ok)) if ok else None,
                       steps_in_linear_regime=len(ok), first_hop_rel=rel[0], last_hop_rel=rel[-1])
            out[key] = row
            print(key, rho, row["growth_per_step_sender_round1"], f"{rel[0]:.3g}", f"{rel[-1]:.3g}", flush=True)
    C.ledger("f21-growth", {"cell": list(cell), "dtype": a.dtype, "delta": a.delta, "nonexpanding": a.nonexpanding,
                            "eps": None if a.state else a.eps, "states": a.state,
                            "perturbation": "first inner-link output + delta * |out| * u (u fixed, seed 11)", "attn": ATTN,
                            "hops": "every tapped latent (thoughts and hand-offs), in episode order", "device": "cpu"}, out)


# ---- radius -------------------------------------------------------------------------------------------------------------
RADIUS_COS, LINE = 0.9, (0.0, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3)


def radius_of(points):
    """points: [(distance, agreement or None)] in increasing distance. The bracket of the first point whose median
    pairwise seed cosine is below RADIUS_COS (or non-finite), or a lower bound if none is."""
    prev = None
    for dist, ag in points:
        if ag is None:
            continue
        if not ag.get("finite", True) or ag["cos_median"] < RADIUS_COS:
            return {"radius_between": [prev, dist], "first_below": dist}
        prev = dist
    return {"radius_above": prev}


def phase_radius(a):
    L0, out = _links(None, 0.0), {}
    for cell in CELLS:
        rows = {}
        for eps in LINE:
            seeds = sorted(RD.glob(f"e2e-{cell}-eps{eps:g}-seed[0-9].pt"))
            if not seeds:
                continue
            g = [per_link(torch.load(f)["grads"]) for f in seeds]
            dist = distance(_links(None, eps), L0)
            rows[f"{eps:g}"] = {l: {"distance": dist[l]["frobenius"], "agreement": agreement([x[l] for x in g])} for l in LINKS}
            rows[f"{eps:g}"]["n_seeds"] = len(g); del g
        out[cell] = {"points": rows, "radius": {l: radius_of([(r[l]["distance"], r[l]["agreement"]) for r in rows.values()]) for l in LINKS}}
        print(cell, json.dumps(out[cell]["radius"]), flush=True)
    C.ledger("f21-radius", {"rule": f"median pairwise jitter-seed cosine < {RADIUS_COS}", "line": "identity + eps * N(0,1), generator seed 1",
                            "distance": "Frobenius, per link, from identity", "source": str(RD)}, out)


# ---- plain: the frozen model alone (measurement for option B) -------------------------------------------------------------
def plain_decode(model, tok, items, masked, mode="cot"):
    """Greedy decode by the frozen model from the pinned prefill of the question (masked: common.mask_q's, the
    episode receiver's start), no latent episode; scored as decode_items scores."""
    out = []
    for it in items:
        q = C.mask_q(it["q"]) if masked else it["q"]
        start = model.get_input_embeddings()(C.prefill_ids(tok, q, mode, "cpu"))
        dec, _ = C.greedy(model, start, DECODE_MAX, tok.eos_token_id)
        text = tok.decode(dec)
        out.append({"id": it["id"], "gold": it["gold"], "text": text, "correct": C.first_int(text) == it["gold"]})
    return out


def phase_plain(a):
    tok, model = load(); evals = C.synth_items(2, 4); dset = decode_set(C.synth_items(1, 20), evals)
    res = {f"{name}_{kind}": plain_decode(model, tok, items, kind == "masked", a.mode)
           for name, items in (("decode32", dset), ("decode", evals)) for kind in ("full", "masked")}
    for k, v in res.items():
        print(k, sum(x["correct"] for x in v), identical_texts(v), flush=True)
    C.ledger("f21-plain", {"model": "frozen, clean (no jitter)", "prefill": f"pinned, mode {a.mode}", "mode": a.mode, "max_new": DECODE_MAX,
                           "eos": "tokenizer eos", "scorer": "common.first_int == gold", "decode_items": [it["id"] for it in dset],
                           "eval_items": [it["id"] for it in evals], "masked": "common.mask_q (the episode receiver's start)",
                           "device": "cpu", "threads": 16},
             {k: {"correct": sum(x["correct"] for x in v), "n": len(v), "identical_texts": identical_texts(v), "items": v} for k, v in res.items()})


# ---- option A's stop rules ----------------------------------------------------------------------------------------------
# Architect ruling on option A (after Scotty's go, 19:51Z), CPU part: three replicates at (12, 1), AdamW 5e-4, 20 steps,
# jitter seeds 0, 1, 2. The four rules of FEEDBACK's F-21 section 6, as code, committed before any replicate ran. A rule
# that cannot be evaluated (an input missing, not finite, or of the wrong kind) is never a pass: it says stop.
USEFUL_RUN = "f21-20261222T153111394Z-695173"  # the useful-step ledger: the jitter-only spread at identity
STEP_COS, STEP_HELD_OUT = 10, 20
COS_LINKS = ("r_in", "r_out_sr")  # r_out_rs has no gradient at one round
COLLAPSE = 100  # rule 5: the step-20 state's last-hop relative difference more than this many times below its first hop
A_SETUP = {"cell": "12x1", "opt": "adamw", "lr": 5e-4, "steps": 20}


def jitter_only_spread(useful):
    """Rule 1's threshold: at identity (eps 0), the four held-out items' mean loss under the clean model and jitter
    seeds 1 and 2 (the useful-step ledger's `base`; item 0 there is the stage 0 item, not held out); their sample
    standard deviation (n - 1), the same estimator rule 1 applies to the replicates."""
    base = useful["results"]["0"]["base"]
    return statistics.stdev([statistics.mean(base[m][1:]) for m in ("clean", "seed:1", "seed:2")])


def stop_rules(reps, spread):
    """reps: one dict per replicate: {"seed", "status", "params_finite", "held_out_20" (four-item mean at step 20 or
    None), "cos_10" ({link: probe agreement at state 10}), "probe_finite" (bool), "decode_trained", "decode_start"
    (correct counts on the 32 decode items, or None), "growth_20" (the growth row of the step-20 state, or None)}.
    spread: jitter_only_spread(). Returns {rule: {"stop", ...}} and
    the verdict: "stop" if any rule stops, else "continue"."""
    r = {}
    means = [x.get("held_out_20") for x in reps]
    if len(reps) < 3 or any(m is None or not math.isfinite(m) for m in means) or not math.isfinite(spread):
        r["1_held_out_disagreement"] = {"stop": True, "why": "not evaluable", "means": means}
    else:
        sd = statistics.stdev(means)
        r["1_held_out_disagreement"] = {"stop": sd > spread, "replicate_sd": sd, "jitter_only_sd": spread, "means": means}
    bad = []
    for x in reps:
        for l in COS_LINKS:
            ag = (x.get("cos_10") or {}).get(l)
            if ag is None or not ag.get("finite", True) or not math.isfinite(ag.get("cos_median", math.nan)) or ag["cos_median"] < RADIUS_COS:
                bad.append({"seed": x.get("seed"), "link": l, "agreement": ag})
    r["2_seed_cosine_at_10"] = {"stop": bool(bad) or len(reps) < 3, "threshold": RADIUS_COS, "failing": bad}
    nonfin = [x.get("seed") for x in reps if x.get("status") != "completed" or x.get("params_finite") is not True or x.get("probe_finite") is not True]
    r["3_non_finite"] = {"stop": bool(nonfin) or len(reps) < 3, "replicates": nonfin}
    worse = [x.get("seed") for x in reps if x.get("decode_trained") is None or x.get("decode_start") is None or x["decode_trained"] <= x["decode_start"]]
    r["4_decode_no_better_than_identity"] = {"stop": bool(worse) or len(reps) < 3, "replicates": worse, "items": DECODE_N,
                                             "counts": [(x.get("decode_trained"), x.get("decode_start")) for x in reps]}
    collapsed, ratios = [], []
    for x in reps:
        g = x.get("growth_20") or {}
        first, last = g.get("first_hop_rel"), g.get("last_hop_rel")
        ok = all(isinstance(v, (int, float)) and math.isfinite(v) for v in (first, last)) and first > 0
        ratios.append(first / last if ok and last > 0 else None)
        if not ok or last * COLLAPSE < first:
            collapsed.append(x.get("seed"))
    r["5_links_ignore_their_thought"] = {"stop": bool(collapsed) or len(reps) < 3, "replicates": collapsed,
                                         "first_over_last": ratios, "threshold": COLLAPSE}
    return r, ("stop" if any(v["stop"] for v in r.values()) else "continue")


def replicate_inputs(traj, probe, growth_20=None):
    """One replicate's stop-rule inputs from its trajectory and probe ledgers (as loaded from JSON), and the growth row
    of its step-20 state."""
    tc, tr = traj["config"], traj["results"]
    assert tc.get("jitter_seed") is not None, f"{traj['run_id']}: not a jittered replicate"
    assert {k: tc.get(k) for k in A_SETUP} == A_SETUP, f"{traj['run_id']}: not option A's setup {A_SETUP}"
    assert probe["config"]["tag"] == tc["tag"], f"{probe['run_id']} probes {probe['config']['tag']}, not {tc['tag']}"
    ev = {e["step"]: e["held_out_loss_mean"] for e in tr.get("evals", [])}
    st = {row["state"]: row for row in probe["results"]["states"]}
    dec = tr.get("decode32") or {}
    count = lambda k: sum(x["correct"] for x in dec[k]) if dec.get(k) else None  # noqa: E731
    return {"seed": tc["jitter_seed"], "status": tr["status"], "params_finite": tr.get("params_finite"),
            "held_out_20": ev.get(STEP_HELD_OUT), "cos_10": (st.get(STEP_COS) or {}).get("agreement"),
            "probe_finite": all(ag is None or ag.get("finite", True) for row in st.values() for ag in row["agreement"].values()),
            "decode_trained": count("trained"), "decode_start": count("start"), "growth_20": growth_20,
            "identical_texts": {k: identical_texts(v) for k, v in dec.items() if v}}


def growth_for(traj, growths):
    """The growth row of the replicate's step-20 state, found by the state file's sha256 (asserted present)."""
    f = Path(traj["config"]["states"]) / f"state-{STEP_HELD_OUT}.pt"; sha = hashlib.sha256(f.read_bytes()).hexdigest()
    rows = [row for g in growths for row in g["results"].values() if isinstance(row, dict) and row.get("state_sha256") == sha]
    assert len(rows) == 1, f"{traj['run_id']}: {len(rows)} growth rows name its step-{STEP_HELD_OUT} state {sha[:12]}"
    return {k: rows[0][k] for k in ("state_sha256", "first_hop_rel", "last_hop_rel", "growth_per_step_sender_round1", "steps_in_linear_regime")}


def phase_astop(a):
    load_run = lambda rid: json.loads((C.RESULTS / f"{rid}.json").read_text())  # noqa: E731
    trajs, probes = [load_run(r) for r in a.traj.split(",")], [load_run(r) for r in a.probe.split(",")]
    growths = [load_run(r) for r in a.growth.split(",")]
    assert len(trajs) == len(probes), "one probe per trajectory, in the same order"
    runs = trajs + probes + growths
    assert all(r["git_dirty_at_start"] is False for r in runs), "a replicate ran on a dirty tree"
    assert len({r["code_sha256"] for r in trajs}) == 1, "the replicates ran different code"
    assert len({r["config"]["jitter_seed"] for r in trajs}) == len(trajs), "two replicates share a jitter seed"
    reps = [replicate_inputs(t, p, growth_for(t, growths)) for t, p in zip(trajs, probes)]
    rules, verdict = stop_rules(reps, jitter_only_spread(load_run(USEFUL_RUN)))
    means = [x["held_out_20"] for x in reps]  # report only (architect ruling): the size of rule 1's numbers
    report = {"held_out_20_means": means, "held_out_20_sd": statistics.stdev(means) if all(m is not None for m in means) and len(means) > 1 else None,
              "identical_texts": {x["seed"]: x["identical_texts"] for x in reps}}
    print(verdict, json.dumps({k: v["stop"] for k, v in rules.items()}), flush=True)
    C.ledger("f21-astop", {"traj": a.traj, "probe": a.probe, "growth": a.growth, "useful_run": USEFUL_RUN, "step_cos": STEP_COS,
                           "step_held_out": STEP_HELD_OUT, "cos_threshold": RADIUS_COS, "cos_links": list(COS_LINKS), "collapse": COLLAPSE,
                           "setup": A_SETUP, "decode_items": DECODE_N},
             {"replicates": reps, "rules": rules, "verdict": verdict, "report": report})


# ---- fp64 ---------------------------------------------------------------------------------------------------------------
def phase_fp64(a):
    cell = CELLS["12x1"]; sig = [float(s) for s in a.sigmas.split(",")]; rows = {}
    with fp64_casts():
        for eps in [float(e) for e in a.eps.split(",")]:
            for v in ["ref"] + [f"{s:g}:{k}" for s in sig for k in range(a.seeds)]:
                tok, model = load(torch.float64); _, _, full, masked, y, _ = build(tok, model, scale(), 0.0)
                L = _links(model, eps).double()
                if v != "ref":
                    s, k = v.split(":"); jitter(model, L, int(k), float(s))
                t0 = time.time()
                with Instrument(model, L) as ins:
                    r = run(model, L, full, masked, y, "cpu", cell=cell)
                assert ins.i == n_steps(*cell) and all(g.dtype == torch.float64 for g in r["grads"].values())
                r["secs"] = round(time.time() - t0, 1)
                torch.save(r, OUTF / f"fp64-12x1-eps{eps:g}-{v.replace(':', '_')}.pt")
                rows[f"{eps:g}/{v}"] = {"loss": float(r["loss"]), "secs": r["secs"], "nonfinite_hops": len(r["nonfinite_hops"])}
                print(eps, v, float(r["loss"]), r["secs"], flush=True)
                del model, L, r, ins, full, masked, y; gc.collect()  # ins holds the model: free both before the next load
    C.ledger("f21-fp64", {"cell": "12x1", "eps": a.eps, "sigmas": a.sigmas, "seeds": a.seeds, "dtype": "fp64 (casts lifted; RoPE constants fp32)",
                          "attn": ATTN, "device": "cpu", "threads": 16}, rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["traj", "probe", "useful", "growth", "fp64", "radius", "astop", "plain"])
    ap.add_argument("--cell", choices=list(CELLS), default="12x1"); ap.add_argument("--opt", choices=["adamw", "sgd"])
    ap.add_argument("--lr", type=float); ap.add_argument("--steps", type=int, default=20); ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--tag"); ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--eps", default="0"); ap.add_argument("--c", default="0.1,1")
    ap.add_argument("--dtype", choices=["fp32", "fp64"], default="fp32"); ap.add_argument("--delta", type=float, default=1e-4)
    ap.add_argument("--m", type=int); ap.add_argument("--rounds", type=int, default=1); ap.add_argument("--nonexpanding", action="store_true")
    ap.add_argument("--sigmas", default="5e-7,6e-8,1e-12")
    ap.add_argument("--jitter-seed", type=int); ap.add_argument("--states"); ap.add_argument("--state")
    ap.add_argument("--traj"); ap.add_argument("--probe"); ap.add_argument("--growth")
    ap.add_argument("--mode", choices=["cot", "direct"], default="cot")  # plain: the pinned prefill's template (cot: the episode's)
    a = ap.parse_args(); OUTF.mkdir(parents=True, exist_ok=True)
    {"traj": phase_traj, "probe": phase_probe, "useful": phase_useful, "growth": phase_growth, "fp64": phase_fp64, "radius": phase_radius,
     "astop": phase_astop, "plain": phase_plain}[a.phase](a)


if __name__ == "__main__":
    C.guarded("f21", main)
