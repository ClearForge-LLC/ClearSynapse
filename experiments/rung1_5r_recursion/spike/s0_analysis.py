"""Stage 0 redesign analysis (s0_redesign.py). Two phases, in this order:

bars   Written before any control or injection run is evaluated. It sets the (b) and (c) bars and the (a) envelope
       from the jitter runs alone, writes them to stage0/redesign/bars.json and to a ledger entry.
         (c) per cell, per step, per quantity (step output h and K/V; VJP into the link input, the prefix K/V and the
             link parameters; for the loss step, the loss and its VJP):
             pass iff finite and rel_l2 <= max(BAR_MARGIN * the largest rel_l2 over jitter seeds 0-4, FLOOR).
             No cosine bar is needed: rel_l2 bounds the whole difference vector, so cos >= sqrt(1 - rel_l2^2).
         (b) at (12, 1) end to end, per tensor of r2_stage0.compare (the loss, each link gradient, the hop maxima):
             pass iff finite and rel_l2 <= BAR_MARGIN * the largest rel_l2 over jitter seeds 0-9. A tensor whose bar
             exceeds 0.1 is "uninformative" (r2_stage0's rule).
         (a) at (40, 3) end to end, per tensor: pass iff finite, rel_l2 <= the largest rel_l2 among the finite jitter
             seeds 0-9 and cosine >= the smallest cosine among them (inside the envelope, no margin).
power  The control (a fresh jitter seed, 100) and the injected errors under (a), (b) and (c); truncated-backprop
       direction agreement (C); card-time estimates (D).
"""
import json
import math
import os

import torch

import common as C
from r2_stage0 import compare
from s0_redesign import BAR_MARGIN, CELLS, OUT, n_steps

FLOOR = 1e-7
BAR_SEEDS_C, CLOUD_SEEDS = range(5), range(10)
CONTROL, INJECTIONS = "seed:100", ["inject:scale1e-3", "inject:scale1e-5", "inject:bf16softmax"]
TRUNC = {"12x1": [4, 12, 13], "40x3": [4, 16, 41, 82]}
B70_40x3_FWD_BWD_S, WINDOW_OVERHEAD_S = 29.0, 21.0  # stage 0 window: fwd+bwd 29.0 s; card off 50 s in all (ledger 075032666Z)


def e2e(cell, v, eps=1e-3, k=None):
    return torch.load(OUT / (f"e2e-{cell}-eps{eps:g}-{v.replace(':', '')}" + ("" if k is None else f"-k{k}") + ".pt"))


def finite_run(r):
    return bool(torch.isfinite(r["loss"]).all()) and all(bool(torch.isfinite(g).all()) for g in r["grads"].values())


def steppass(cell, v):
    return torch.load(OUT / f"steppass-{cell}-{v.replace(':', '')}.pt")


def phase_bars(a):
    bars = {"margin": BAR_MARGIN, "floor": FLOOR, "rule": __doc__.split("bars   ")[1].split("power  ")[0].strip(), "c": {}, "b": {}, "a": {}}
    for cell in CELLS:  # (c)
        passes = [steppass(cell, f"seed:{s}") for s in BAR_SEEDS_C]
        rows = []
        for i in range(len(passes[0])):
            keys = passes[0][i]["m"].keys()
            worst = {k: max(p[i]["m"][k]["rel"] if p[i]["m"][k]["finite"] else math.inf for p in passes) for k in keys}
            rows.append({"i": i, "role": passes[0][i]["role"], "link": passes[0][i]["link"], "worst_jitter": worst,
                         "bar": {k: max(BAR_MARGIN * w, FLOOR) for k, w in worst.items()}})
        bars["c"][cell] = rows
    ref = e2e("12x1", "ref")  # (b)
    ms = [compare(e2e("12x1", f"seed:{s}"), ref) for s in CLOUD_SEEDS]
    for k in (k for k in ms[0] if not k.startswith("_")):
        w = max((m[k]["rel_l2"] if m[k]["finite"] else math.inf) for m in ms)
        bars["b"][k] = {"worst_jitter": w, "rel_l2_max": BAR_MARGIN * w, "informative": BAR_MARGIN * w <= 0.1}
    ref = e2e("40x3", "ref")  # (a)
    runs = {s: e2e("40x3", f"seed:{s}") for s in CLOUD_SEEDS}
    fin = [s for s, r in runs.items() if finite_run(r)]
    ms = [compare(runs[s], ref) for s in fin]
    bars["a"] = {"finite_members": fin, "nonfinite_members": [s for s in runs if s not in fin],
                 "envelope": {k: {"rel_l2_max": max(m[k]["rel_l2"] for m in ms),
                                  "cosine_min": min((m[k]["cosine"] for m in ms if m[k]["cosine"] is not None), default=None)}
                              for k in ms[0] if not k.startswith("_")}}
    (OUT / "bars.json").write_text(json.dumps(C._clean(bars), indent=1))
    summ = {cell: {k: [min(r["bar"][k] for r in rows if k in r["bar"]), max(r["bar"][k] for r in rows if k in r["bar"])]
                   for k in {k for r in rows for k in r["bar"]}} for cell, rows in bars["c"].items()}
    C.ledger("s0-redesign-bars", {"margin": BAR_MARGIN, "floor": FLOOR, "seeds_c": list(BAR_SEEDS_C), "cloud_seeds": list(CLOUD_SEEDS),
                                  "rule": bars["rule"]},
             {"file": "stage0/redesign/bars.json", "c_bar_range_per_quantity": summ, "b": bars["b"], "a": bars["a"]})


def judge_c(bars, cell, v):
    fails = []
    for row, s in zip(bars["c"][cell], steppass(cell, v)):
        for k, x in s["m"].items():
            if not x["finite"] or x["rel"] > row["bar"][k]:
                fails.append({"i": s["i"], "role": s["role"], "link": s["link"], "q": k, "rel": x["rel"], "bar": row["bar"][k]})
    return {"pass": not fails, "failing_step_quantities": len(fails), "of": sum(len(s["m"]) for s in bars["c"][cell]),
            "failing_steps": len({f["i"] for f in fails}), "first": fails[:3],
            "worst_ratio": max((f["rel"] / f["bar"] if f["rel"] is not None and f["bar"] > 0 else math.inf for f in fails), default=None)}


def judge_b(bars, v):
    m = compare(e2e("12x1", v), e2e("12x1", "ref")); rows = {}
    for k, th in bars["b"].items():
        x = m[k]
        rows[k] = ("FAIL (non-finite)" if not x["finite"] else "uninformative" if not th["informative"]
                   else "pass" if x["rel_l2"] <= th["rel_l2_max"] else "FAIL")
    return {"pass": all(r in ("pass", "uninformative") for r in rows.values()) and any(r == "pass" for r in rows.values()),
            "rows": rows, "rel_l2": {k: m[k]["rel_l2"] for k in rows}}


def judge_a(bars, v):
    r = e2e("40x3", v)
    if not finite_run(r):
        return {"pass": False, "why": "non-finite"}
    m = compare(r, e2e("40x3", "ref")); out = {}
    for k, env in bars["a"]["envelope"].items():
        x = m[k]
        ok = x["finite"] and x["rel_l2"] <= env["rel_l2_max"] and (env["cosine_min"] is None or x["cosine"] is None or x["cosine"] >= env["cosine_min"])
        out[k] = "pass" if ok else "FAIL"
    return {"pass": all(o == "pass" for o in out.values()), "rows": out}


def link_vec(r, link):
    return torch.cat([g.flatten() for n, g in r["grads"].items() if n.startswith(link + ".")])


def cos(x, y):
    nx, ny = float(x.norm()), float(y.norm())
    return float(torch.dot(x, y) / (nx * ny)) if nx > 0 and ny > 0 and math.isfinite(nx) and math.isfinite(ny) else None


def truncation(cell):
    """C: per backprop length K, per link: cosine between jitter seeds (pairwise, ref and seeds 0-3) and against the
    reference's full-backprop gradient."""
    out = {}
    for k in TRUNC[cell] + [None]:
        runs = [e2e(cell, v, k=k) for v in ["ref"] + [f"seed:{s}" for s in range(4)]]
        full = e2e(cell, "ref")
        row = {}
        for link in ("r_in", "r_out_sr", "r_out_rs"):
            vs = [link_vec(r, link) for r in runs if finite_run(r)]
            if not vs or float(vs[0].norm()) == 0:
                row[link] = "no gradient at this length"; continue
            pair = [cos(x, y) for i, x in enumerate(vs) for y in vs[i + 1:]]
            pair = [p for p in pair if p is not None]
            row[link] = {"seed_cos_min": min(pair), "seed_cos_median": sorted(pair)[len(pair) // 2], "pairs": len(pair),
                         "cos_vs_full_ref": cos(vs[0], link_vec(full, link)),
                         "norm_spread_max_over_min": max(float(v.norm()) for v in vs) / min(float(v.norm()) for v in vs)}
        out["full" if k is None else str(k)] = {"finite_runs": sum(finite_run(r) for r in runs), "links": row}
    return out


def step_ledgers():
    """Completed one-step-pass ledgers on committed code (results/spike), oldest first."""
    rows = [json.loads(f.read_text()) for f in sorted(C.RESULTS.glob("s0-redesign-*.json"))]
    return [r for r in rows if r["status"] == "completed" and not r["git_dirty_at_start"] and "steps" in r["results"]
            and r["config"].get("variants", "").startswith("seed:") and "," not in r["config"]["variants"]]


def phase_power(a):
    bars = json.loads((OUT / "bars.json").read_text())
    vs = [CONTROL] + INJECTIONS
    power = {v: {"a_cloud_40x3": judge_a(bars, v), "b_e2e_12x1": judge_b(bars, v),
                 "c_steps_12x1": judge_c(bars, "12x1", v), "c_steps_40x3": judge_c(bars, "40x3", v)} for v in vs}
    trunc = {cell: truncation(cell) for cell in CELLS}
    # D: card time. The B70's (40, 3) fwd+bwd took 29.0 s against the CPU's; scale every CPU time by that ratio.
    ratio = B70_40x3_FWD_BWD_S / e2e("40x3", "ref")["secs"]; cpu_12 = e2e("12x1", "ref")["secs"]
    step_secs = {}
    for r in step_ledgers():  # one jittered variant + the reference per step: the device runs one of the two
        step_secs.setdefault(r["config"]["cell"], r["results"]["secs"] / 2)
    sizes = {cell: os.path.getsize(OUT / f"steps-{cell}.pt") for cell in CELLS}
    est = {"b70_over_cpu_ratio": ratio, "window_overhead_s": WINDOW_OVERHEAD_S,
           "a_cloud_40x3_s": WINDOW_OVERHEAD_S + B70_40x3_FWD_BWD_S,
           "b_e2e_12x1_s": WINDOW_OVERHEAD_S + cpu_12 * ratio,
           **{f"c_steps_{cell}_s": WINDOW_OVERHEAD_S + s * ratio for cell, s in step_secs.items()},
           "c_recorded_state_bytes": sizes,
           "assumptions": "B70 speed scales from its measured (40, 3) fwd+bwd (29.0 s) by the CPU time ratio; the one-step VJP on the "
                          "B70 is not measured. Overhead = stage 0's card-off time (50 s) minus its compute (29 s): stop, model to xpu, "
                          "release, start. The 20 s restore re-probe comes after the unit is up. Uploading the recorded state is not counted."}
    C.ledger("s0-redesign-power", {"bars_file": "stage0/redesign/bars.json", "control": CONTROL, "injections": INJECTIONS, "trunc": TRUNC},
             {"power": power, "truncation": trunc, "card_time": est})
    print(json.dumps(C._clean({"power": {v: {k: x["pass"] for k, x in p.items()} for v, p in power.items()}, "card_time": est}), indent=1))
