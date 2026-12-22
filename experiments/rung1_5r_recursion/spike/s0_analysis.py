"""Stage 0 redesign analysis (s0_redesign.py). Two phases, in this order:

bars   Written before any control or injection run exists. It sets the (b) and (c) bars and the (a) envelope from the
       jitter runs alone, and writes them to stage0/redesign/bars.json and to a ledger entry.
         (c) per cell, per step, per quantity (step output h and K/V; VJP into the link input, the prefix K/V and the
             link parameters; for the loss step, the loss and its VJP): bar = max(BAR_MARGIN x the largest rel_l2 over
             jitter seeds 0-4, FLOOR). A quantity is "uninformative" (no bar) when a jitter run or the reference is
             non-finite there, or the reference is zero while a jitter run is not. The device passes iff every
             informative quantity is finite and within its bar. No cosine bar is needed: rel_l2 bounds the whole
             difference vector, so cos >= sqrt(1 - rel_l2^2).
         (b) at (12, 1) end to end, per tensor of r2_stage0.compare, at eps 1e-3 (stage 0's links) and at eps 0
             (identity, where training starts): bar = BAR_MARGIN x the largest rel_l2 over jitter seeds 0-9.
             "trivial" if the reference and every member are zero (R_out_rs at r = 1), "uninformative" if a member is
             non-finite or the bar exceeds 0.1. The device passes iff it is finite and every informative tensor is
             within its bar; with no informative tensor the check is "uninformative", never a pass.
         (a) at (40, 3) end to end, eps 1e-3, per tensor: the device passes iff it is finite, its rel_l2 is at most the
             largest among the finite jitter seeds 0-9 and its cosine at least the smallest (the envelope, no margin).
power  The control (a fresh jitter seed, 100) and the injected errors under (a), (b) and (c); each check's false-alarm
       rate by leave-one-out over its own jitter members; truncated-backprop direction agreement (C); card time (D).
"""
import json
import math
import os

import torch

import common as C
from r2_stage0 import compare
from s0_redesign import BAR_MARGIN, CELLS, OUT

FLOOR = 1e-7
SEEDS_C, CLOUD = list(range(5)), list(range(10))
CONTROL, INJECTIONS = "seed:100", ["inject:scale1e-3", "inject:scale1e-5", "inject:bf16softmax"]
TRUNC = {("12x1", 1e-3): [4, 12, 13], ("40x3", 1e-3): [4, 16, 41, 82], ("12x1", 0.0): [4, 12, 13], ("40x3", 0.0): [16, 82]}
B70_40x3_FWD_BWD_S, WINDOW_OVERHEAD_S = 29.0, 21.0  # stage 0 window: fwd+bwd 29.0 s; card off 50 s in all (ledger 075032666Z)


def e2e(cell, v, eps=1e-3, k=None):
    return torch.load(OUT / (f"e2e-{cell}-eps{eps:g}-{v.replace(':', '')}" + ("" if k is None else f"-k{k}") + ".pt"))


def finite_run(r):
    return bool(torch.isfinite(r["loss"]).all()) and all(bool(torch.isfinite(g).all()) for g in r["grads"].values())


def steppass(cell, v):
    return torch.load(OUT / f"steppass-{cell}-{v.replace(':', '')}.pt")


def fin(x):
    return x is not None and math.isfinite(x)


# ---- (c) ----------------------------------------------------------------------------------------------------------------
def c_bars(passes):
    rows = []
    for i in range(len(passes[0])):
        bar = {}
        for k in passes[0][i]["m"]:
            ms = [p[i]["m"][k] for p in passes]
            ok = all(m["finite"] and fin(m["rel"]) for m in ms)
            bar[k] = max(BAR_MARGIN * max(m["rel"] for m in ms), FLOOR) if ok else None
        rows.append({"i": i, "role": passes[0][i]["role"], "link": passes[0][i]["link"], "bar": bar})
    return rows


def c_judge(rows, sp):
    fails, n, unin = [], 0, 0
    for row, s in zip(rows, sp):
        for k, x in s["m"].items():
            b = row["bar"][k]
            if b is None:
                unin += 1; continue
            n += 1
            if not x["finite"] or not fin(x["rel"]) or x["rel"] > b:
                fails.append({"i": s["i"], "role": s["role"], "link": s["link"], "q": k, "rel": x["rel"], "bar": b})
    return {"pass": not fails, "judged": n, "uninformative": unin, "failing": len(fails), "failing_steps": len({f["i"] for f in fails}),
            "first": fails[:3], "worst_ratio": max((f["rel"] / f["bar"] if fin(f["rel"]) else math.inf for f in fails), default=None)}


# ---- (b) ----------------------------------------------------------------------------------------------------------------
def b_bars(ref, members):
    ms = [compare(m, ref) for m in members]; out = {}
    for k in (k for k in ms[0] if not k.startswith("_")):
        xs = [m[k] for m in ms]
        if all(x["finite"] and x.get("zero_reference") and x["rel_l2"] == 0 for x in xs):
            out[k] = {"kind": "trivial"}
        elif not all(x["finite"] and fin(x["rel_l2"]) for x in xs):
            out[k] = {"kind": "uninformative", "why": "a jitter member is not finite"}
        else:
            w = max(x["rel_l2"] for x in xs); T = BAR_MARGIN * w
            out[k] = {"kind": "informative" if T <= 0.1 else "uninformative", "worst_jitter": w, "rel_l2_max": T}
    return out


def b_judge(bars, dev, ref):
    if not finite_run(dev):
        return {"verdict": "FAIL (non-finite)"}
    m = compare(dev, ref); rows = {}
    for k, b in bars.items():
        rows[k] = (b["kind"] if b["kind"] != "informative" else
                   "pass" if fin(m[k]["rel_l2"]) and m[k]["rel_l2"] <= b["rel_l2_max"] else "FAIL")
    verdict = ("FAIL" if "FAIL" in rows.values() else "pass" if "pass" in rows.values() else "uninformative")
    return {"verdict": verdict, "rows": rows, "rel_l2": {k: m[k]["rel_l2"] for k in rows}}


# ---- (a) ----------------------------------------------------------------------------------------------------------------
def a_env(ref, members):
    ms = [compare(m, ref) for m in members if finite_run(m)]
    return {k: {"rel_l2_max": max(m[k]["rel_l2"] for m in ms),
                "cosine_min": min((m[k]["cosine"] for m in ms if m[k]["cosine"] is not None), default=None)}
            for k in ms[0] if not k.startswith("_")}


def a_judge(env, dev, ref):
    if not finite_run(dev):
        return {"verdict": "FAIL (non-finite)"}
    m = compare(dev, ref); out = {}
    for k, e in env.items():
        x = m[k]
        ok = fin(x["rel_l2"]) and x["rel_l2"] <= e["rel_l2_max"] and (e["cosine_min"] is None or x["cosine"] is None or x["cosine"] >= e["cosine_min"])
        out[k] = "pass" if ok else "FAIL"
    return {"verdict": "pass" if all(o == "pass" for o in out.values()) else "FAIL", "failing": [k for k, o in out.items() if o == "FAIL"]}


def b_members(eps):
    return e2e("12x1", "ref", eps), [e2e("12x1", f"seed:{s}", eps) for s in CLOUD]


def a_members():
    return e2e("40x3", "ref"), {s: e2e("40x3", f"seed:{s}") for s in CLOUD}


def phase_bars(a):
    rule = __doc__.split("bars   ")[1].split("power  ")[0].strip()
    bars = {"margin": BAR_MARGIN, "floor": FLOOR, "rule": rule, "c": {}, "b": {}, "a": {}}
    for cell in CELLS:
        bars["c"][cell] = c_bars([steppass(cell, f"seed:{s}") for s in SEEDS_C])
    for eps in (1e-3, 0.0):
        ref, ms = b_members(eps)
        bars["b"][f"{eps:g}"] = b_bars(ref, ms)
    ref, runs = a_members()
    bars["a"] = {"finite_members": [s for s, r in runs.items() if finite_run(r)],
                 "nonfinite_members": [s for s, r in runs.items() if not finite_run(r)], "envelope": a_env(ref, list(runs.values()))}
    (OUT / "bars.json").write_text(json.dumps(C._clean(bars), indent=1))
    summ = {cell: {"uninformative": sum(v is None for r in rows for v in r["bar"].values()),
                   "judged": sum(v is not None for r in rows for v in r["bar"].values()),
                   "bar_range": {k: [min(r["bar"][k] for r in rows if r["bar"].get(k) is not None),
                                     max(r["bar"][k] for r in rows if r["bar"].get(k) is not None)]
                                 for k in {k for r in rows for k in r["bar"]} if any(r["bar"].get(k) is not None for r in rows)}}
            for cell, rows in bars["c"].items()}
    C.ledger("s0-redesign-bars", {"margin": BAR_MARGIN, "floor": FLOOR, "seeds_c": SEEDS_C, "cloud_seeds": CLOUD, "rule": rule},
             {"file": "stage0/redesign/bars.json", "c": summ, "b": bars["b"], "a": bars["a"]})


# ---- power ----------------------------------------------------------------------------------------------------------------
def false_alarms():
    """Leave-one-out over each check's own jitter members: how often an honest member fails the bar built from the rest."""
    out = {}
    for cell in CELLS:
        ps = {s: steppass(cell, f"seed:{s}") for s in SEEDS_C}
        out[f"c_{cell}"] = [c_judge(c_bars([ps[t] for t in SEEDS_C if t != s]), ps[s])["pass"] for s in SEEDS_C]
    for eps in (1e-3, 0.0):
        ref, ms = b_members(eps)
        out[f"b_eps{eps:g}"] = [b_judge(b_bars(ref, ms[:i] + ms[i + 1:]), ms[i], ref)["verdict"] for i in range(len(ms))]
    ref, runs = a_members()
    finite = [s for s, r in runs.items() if finite_run(r)]
    out["a_40x3"] = [a_judge(a_env(ref, [runs[t] for t in finite if t != s]), runs[s], ref)["verdict"] for s in finite]
    return out


def link_vec(r, link):
    return torch.cat([g.flatten() for n, g in r["grads"].items() if n.startswith(link + ".")])


def cos(x, y):
    nx, ny = float(x.norm()), float(y.norm())
    return float(torch.dot(x, y) / (nx * ny)) if nx > 0 and ny > 0 and math.isfinite(nx) and math.isfinite(ny) else None


def truncation(cell, eps):
    """C: per backprop length K, per link: cosine between the jitter runs (ref and seeds 0-3, pairwise) and against the
    reference's full-backprop gradient."""
    out = {}
    full = e2e(cell, "ref", eps)
    for k in TRUNC[(cell, eps)] + [None]:
        runs = [e2e(cell, v, eps, k) for v in ["ref"] + [f"seed:{s}" for s in range(4)]]
        good = [r for r in runs if finite_run(r)]; row = {}
        for link in ("r_in", "r_out_sr", "r_out_rs"):
            vs = [link_vec(r, link) for r in good]
            if len(vs) < 2:
                row[link] = f"{len(vs)} finite run(s)"; continue
            if float(vs[0].norm()) == 0:
                row[link] = "no gradient at this length"; continue
            pair = [c for i, x in enumerate(vs) for y in vs[i + 1:] if (c := cos(x, y)) is not None]
            row[link] = {"seed_cos_min": min(pair), "seed_cos_median": sorted(pair)[len(pair) // 2], "pairs": len(pair),
                         "abs_cos_min": min(abs(p) for p in pair),
                         "ref_cos_vs_full_ref": cos(link_vec(runs[0], link), link_vec(full, link)) if finite_run(runs[0]) and finite_run(full) else None,
                         "norm_max_over_min": max(float(v.norm()) for v in vs) / min(float(v.norm()) for v in vs)}
        out["full" if k is None else str(k)] = {"finite_runs": len(good), "links": row}
    return out


def step_ledgers():
    """Completed one-step-pass ledgers with one jitter seed (results/spike), oldest first."""
    rows = [json.loads(f.read_text()) for f in sorted(C.RESULTS.glob("s0-redesign-*.json"))]
    return [r for r in rows if r["status"] == "completed" and "steps" in r["results"]
            and r["config"].get("variants", "").startswith("seed:") and "," not in r["config"]["variants"]]


def phase_judge(a):
    """Further device variants against the frozen bars (bars.json is read, never rewritten; its hash is recorded): (c)
    at both cells and (b) at (12, 1) identity. Per variant also the direct effect: each quantity's rel at the first
    step that differs from the reference (how large the planted error is before anything compounds)."""
    import hashlib
    raw = (OUT / "bars.json").read_bytes(); bars = json.loads(raw); out = {}
    ref0 = e2e("12x1", "ref", 0.0)
    for v in a.variants.split(","):
        out[v] = {"b_12x1_eps0": b_judge(bars["b"]["0"], e2e("12x1", v, 0.0), ref0)}
        for cell in CELLS:
            sp = steppass(cell, v); c = c_judge(bars["c"][cell], sp)
            first = next((s for s in sp if any(x["rel"] for x in s["m"].values())), None)
            c["first_differing_step"] = None if first is None else {"i": first["i"], "role": first["role"], "rel": {k: x["rel"] for k, x in first["m"].items()}}
            c["max_rel_over_bar"] = max((x["rel"] / r["bar"][k] for r, s in zip(bars["c"][cell], sp) for k, x in s["m"].items()
                                         if r["bar"][k] and fin(x["rel"])), default=None)  # None: nothing finite to compare
            out[v][f"c_{cell}"] = c
    C.ledger("s0-redesign-judge", {"bars_file": "stage0/redesign/bars.json", "bars_sha256": hashlib.sha256(raw).hexdigest(),
                                   "variants": a.variants, "note": "bars frozen: judged against bars.json as written at 10:23:01Z"}, out)
    print(json.dumps(C._clean({v: {k: x.get("verdict", x.get("pass")) for k, x in o.items()} for v, o in out.items()}), indent=1))


def phase_power(a):
    bars = json.loads((OUT / "bars.json").read_text())
    ref12 = {e: e2e("12x1", "ref", e) for e in (1e-3, 0.0)}; ref40 = e2e("40x3", "ref")
    power = {}
    for v in [CONTROL] + INJECTIONS:
        power[v] = {"a_40x3": a_judge(bars["a"]["envelope"], e2e("40x3", v), ref40),
                    **{f"b_12x1_eps{e:g}": b_judge(bars["b"][f"{e:g}"], e2e("12x1", v, e), ref12[e]) for e in (1e-3, 0.0)},
                    **{f"c_{cell}": c_judge(bars["c"][cell], steppass(cell, v)) for cell in CELLS}}
    trunc = {f"{cell}_eps{eps:g}": truncation(cell, eps) for cell, eps in TRUNC}
    ratio = B70_40x3_FWD_BWD_S / ref40["secs"]
    step_secs = {}
    for r in step_ledgers():  # one jittered variant + the reference per step: the device runs one of the two
        step_secs.setdefault(r["config"]["cell"], r["results"]["secs"] / 2)
    est = {"b70_over_cpu_ratio": ratio, "window_overhead_s": WINDOW_OVERHEAD_S,
           "a_cloud_40x3_s": WINDOW_OVERHEAD_S + B70_40x3_FWD_BWD_S,
           "b_e2e_12x1_s": WINDOW_OVERHEAD_S + ref12[1e-3]["secs"] * ratio,
           **{f"c_steps_{cell}_s": WINDOW_OVERHEAD_S + s * ratio for cell, s in step_secs.items()},
           "c_recorded_state_bytes": {cell: os.path.getsize(OUT / f"steps-{cell}.pt") for cell in CELLS},
           "assumptions": "B70 speed scales from its measured (40, 3) fwd+bwd (29.0 s) by the CPU time ratio; the one-step VJP on the "
                          "B70 is not measured. Overhead = stage 0's card-off time (50 s) minus its compute (29 s): stop, model to xpu, "
                          "release, start. The 20 s restore re-probe comes after the unit is up. Uploading the recorded state is not counted."}
    fa = false_alarms()
    C.ledger("s0-redesign-power", {"bars_file": "stage0/redesign/bars.json", "control": CONTROL, "injections": INJECTIONS,
                                   "trunc": {f"{c}_eps{e:g}": ks for (c, e), ks in TRUNC.items()}},
             {"power": power, "false_alarms_leave_one_out": fa, "truncation": trunc, "card_time": est})
    print(json.dumps(C._clean({"power": {v: {k: x.get("verdict", x.get("pass")) for k, x in p.items()} for v, p in power.items()},
                               "false_alarms": fa, "card_time": est}), indent=1))
