"""SYN-WO-1000 stage 0 redesign: the check window (architect and coordinator, 2026-12-22). Written and tested on the
CPU with fakes; no window may open without Scotty's okay, and none was opened.

One window, the resident model off (card_window.Window), runs on the card, in order, each part twice back to back:
    (c) at (12, 1), passes 1 and 2;  (b) at (12, 1) identity, passes 1 and 2;  (c) at (40, 3), passes 1 and 2.
Pass 1 against pass 2 is the card's own repeat noise; each pass against the CPU is the card's difference; the bars
(bars.json, frozen) are judged by s0_analysis's c and b judges. Each part is saved as it finishes; a part that did not
finish reads "not run", never "pass".

Pinned inputs: bars.json and both recorded-state files must have the SHA-256 the power run used (PINNED), or the
window and the judge refuse. All CPU work is done before the card is taken: the model load, the inputs, and the CPU
reference one-step outputs (phase refs, saved beforehand). On the card: the recorded state's upload (once per cell,
about 250 MB in all), then the one-step passes, with every prefix rebuilt on the card from the uploaded outputs.

Stops: between steps the driver stops itself at its own deadline (CAP_S - STOP_MARGIN_S from its start), so the card's
release and the unit's start run as on any exit; s0_supervise.py, a separate process, is the hard cap at CAP_S for a
driver that cannot stop itself (a hung kernel).

Phases
  refs    CPU, before any window: the CPU fp32 one-step outputs of every recorded step at both cells.
  window  --furnace DIR --okay TEXT: the window (start it through s0_supervise.py).
  dry     the same parts on the CPU with no window: checks the pipeline end to end (CPU against itself: zero difference).
  judge   --out DIR: the verdicts of a window's (or a dry run's) saved parts.
"""
import argparse
import datetime
import json
import sys
import time

import torch

import common as C
import s0_analysis as A
from r2_stage0 import ATTN, build, compare, run
from s0_redesign import CELLS, OUT, loss_step, metric, one_step, setup, sha_file

CAP_S, STOP_MARGIN_S = 600, 150  # the hard cap (architect); the driver's own stop leaves room for release, start, probes
PIECES = [("c", "12x1", 1), ("c", "12x1", 2), ("b", "12x1", 1), ("b", "12x1", 2), ("c", "40x3", 1), ("c", "40x3", 2)]
PINNED = {  # what the power run (s0-redesign-...112340813Z) used: its steps ledgers' record_sha256, bars.json as written at 10:23:01Z
    "bars.json": "e95e74216994c6f6b73eb16a9437ecb88e51d18ee81cf312ff75e5a5796471d1",
    "steps-12x1.pt": "f1c62235be7c0ae9bd1c11a162c10c214654ffbc5801e30161d119911ebf843a",
    "steps-40x3.pt": "e68d560515dfd0361229ddc2ee844166df2d7a0d35bfdc78ecea188e99ca359f",
    "e2e-12x1-eps0-ref.pt": "1beeb05e1b018d5960f66d84dc2f2d61b4452e617a184e41c57b75aa09a9b764",  # (b)'s CPU reference
}


def piece_name(kind, cell, n):
    return f"{kind}-{cell}-pass{n}"


def check_pins(out=None):
    for f, want in PINNED.items():
        got = sha_file((out or OUT) / f)
        if got != want:
            raise SystemExit(f"{f} has SHA-256 {got[:12]}..., not the {want[:12]}... the power run used: refused")


def sync(dev):
    if dev == "xpu":
        torch.xpu.synchronize()


def upload(rec, dev):
    """The recorded state on dev, once: each step's input, cotangents and outputs (the outputs build the prefixes)."""
    mv = lambda t: None if t is None else t.to(dev)  # noqa: E731
    steps = [{**st, "x": mv(st["x"]), "g": [mv(g) for g in st["g"]], "out": [mv(o) for o in st["out"]]} for st in rec["steps"]]
    return steps, {"hs": rec["lm"]["hs"].to(dev)}, rec["y"].to(dev)


def step_outputs(model, L, up, stop_at):
    """Every recorded step's one-step outputs and VJPs (then the loss step), as CPU tensors, with each prefix rebuilt
    from the same role's earlier recorded outputs (s0_redesign.prefixes, on the device). Stops between steps once
    stop_at has passed; returns (outputs, finished)."""
    steps, lm, y = up; hist, outs = {"sender": [], "receiver": []}, []
    for st in steps + [None]:
        if time.time() > stop_at:
            return outs, False
        if st:
            h = hist[st["role"]]
            pre = None if not h else [torch.cat([o[j] for o in h], -2) for j in range(1, len(st["out"]))]
            assert (0 if pre is None else pre[0].shape[-2]) == st["prefix_len"], "prefix length mismatch"
            o = one_step(model, L, st, pre); h.append(st["out"])
        else:
            o = loss_step(model, lm, y)
        outs.append({q: v.detach().to("cpu") for q, v in o.items()})
    return outs, True


def phase_refs(a):
    check_pins(); model, full, masked, y, L = setup(1e-3); out = {}
    for cell in CELLS:
        t0 = time.time(); outs, _ = step_outputs(model, L, upload(torch.load(OUT / f"steps-{cell}.pt"), "cpu"), float("inf"))
        torch.save({"record_sha256": PINNED[f"steps-{cell}.pt"], "outs": outs}, OUT / f"window-refs-{cell}.pt")
        out[cell] = {"steps": len(outs), "secs": round(time.time() - t0, 1), "file": f"window-refs-{cell}.pt",
                     "sha256": sha_file(OUT / f"window-refs-{cell}.pt")}
    C.ledger("s0-window-refs", {"device": "cpu", "dtype": "fp32", "attn": ATTN, "threads": 16, "pinned": PINNED}, out)


def prepare():
    """Everything the CPU does, before the card: the model, the (c) links and records, the (b) inputs."""
    check_pins()
    for cell in CELLS:
        if torch.load(OUT / f"window-refs-{cell}.pt")["record_sha256"] != PINNED[f"steps-{cell}.pt"]:
            raise SystemExit(f"window-refs-{cell}.pt was not made from the pinned record: refused")
    model, full, masked, y, L = setup(1e-3)
    import s0_redesign as R
    b = build(R.TOK, model, R.SCALE, 0.0)
    return {"model": model, "L": L, "records": {c: torch.load(OUT / f"steps-{c}.pt") for c in CELLS}, "b": b}


def device_parts(prep, dev, stop_at, out, log):
    """The parts in order on dev, each saved as it finishes (a stopped part is saved as unfinished, the rest not run)."""
    out.mkdir(parents=True, exist_ok=True); model, L = prep["model"], prep["L"]
    t0 = time.time(); model.to(dev); L.to(dev); sync(dev); log["model_to_device_s"] = round(time.time() - t0, 1)
    up = {}
    for kind, cell, n in PIECES:
        name = piece_name(kind, cell, n); t1 = time.time()
        if time.time() > stop_at:
            log[name] = "not run (the driver's deadline)"; continue
        if kind == "c":
            if cell not in up:
                up.clear(); t2 = time.time(); up[cell] = upload(prep["records"][cell], dev); sync(dev)
                log[f"upload-{cell}_s"] = round(time.time() - t2, 2)
            res, done = step_outputs(model, L, up[cell], stop_at)
        else:
            it, scale, full, masked, y, L0 = prep["b"]
            res, done = run(model, L0, full, masked, y, dev, cell=CELLS["12x1"]), True
            L0.to("cpu")
        sync(dev)
        torch.save({"finished": done, "result": res}, out / f"{name}.pt")
        log[name] = {"finished": done, "secs": round(time.time() - t1, 1)}
        (out / "parts.json").write_text(json.dumps(log, indent=1))
    up.clear()


def judge(out):
    """Verdicts from the saved parts against the frozen bars. A part not saved, or saved unfinished, reads "not run"."""
    check_pins(); bars = json.loads((OUT / "bars.json").read_text()); res = {}
    saved = {p: torch.load(out / f"{piece_name(*p)}.pt") for p in PIECES if (out / f"{piece_name(*p)}.pt").exists()}
    done = {p: s["result"] for p, s in saved.items() if s["finished"]}
    bref = A.e2e("12x1", "ref", 0.0)
    for p in PIECES:
        kind, cell, n = p; name = piece_name(*p)
        if p not in done:
            res[name] = {"verdict": "not run", "saved_unfinished": p in saved}; continue
        if kind == "c":
            ref = torch.load(OUT / f"window-refs-{cell}.pt")["outs"]
            rows = [{"i": k, "role": b["role"], "link": b["link"], "m": {q: metric(o[q], r[q]) for q in r}}
                    for k, (o, r, b) in enumerate(zip(done[p], ref, bars["c"][cell]))]
            j = A.c_judge(bars["c"][cell], rows)
            res[name] = {**j, "verdict": "pass" if j["pass"] else "FAIL"}
        else:
            res[name] = A.b_judge(bars["b"]["0"], done[p], bref)
    for kind, cell in [("c", "12x1"), ("b", "12x1"), ("c", "40x3")]:
        p1, p2 = (kind, cell, 1), (kind, cell, 2)
        if p1 in done and p2 in done:  # the card's own repeat noise
            res[f"repeat-{kind}-{cell}"] = (repeat_c(done[p1], done[p2], bars["c"][cell]) if kind == "c"
                                            else {k: v["rel_l2"] for k, v in compare(done[p2], done[p1]).items() if not k.startswith("_")})
    return res


def repeat_c(p1, p2, bars):
    """Pass 1 against pass 2, per quantity: the largest rel, and the largest rel over the CPU jitter's own (bar / margin)."""
    out = {}
    for row, s1, s2 in zip(bars, p1, p2):
        for q in s1:
            m = metric(s1[q], s2[q]); jit = None if row["bar"].get(q) is None else row["bar"][q] / A.BAR_MARGIN
            o = out.setdefault(q, {"max_rel": 0.0, "max_rel_over_cpu_jitter": 0.0, "nonfinite": 0})
            if not m["finite"] or m["rel"] is None:
                o["nonfinite"] += 1; continue
            o["max_rel"] = max(o["max_rel"], m["rel"])
            if jit:
                o["max_rel_over_cpu_jitter"] = max(o["max_rel_over_cpu_jitter"], m["rel"] / jit)
    return out


def stamp():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def phase_dry(a):
    t0 = time.time(); prep = prepare(); out = OUT / f"dry-{stamp()}"; log = {}
    device_parts(prep, "cpu", t0 + (a.dry_stop_s or float("inf")), out, log)
    res = judge(out)
    C.ledger("s0-window-dry", {"device": "cpu", "out": str(out), "pinned": PINNED, "dry_stop_s": a.dry_stop_s}, {"parts": log, "judgement": res})
    print(json.dumps(C._clean({k: v.get("verdict", "summary") if isinstance(v, dict) else v for k, v in res.items()}), indent=1))


def phase_judge(a):
    res = judge(OUT / a.out)
    C.ledger("s0-window-judge", {"out": a.out, "pinned": PINNED}, res)


def phase_window(a):
    from card_window import Window
    t0 = time.time(); prep = prepare(); name = f"window-{stamp()}"; out = OUT / name; log = {}
    config = {"parts": [piece_name(*p) for p in PIECES], "cap_s": CAP_S, "driver_stop_s": CAP_S - STOP_MARGIN_S, "device": "xpu",
              "dtype": "fp32", "attn": ATTN, "pinned": PINNED, "out": str(out), "okay": a.okay}
    stop_at = t0 + CAP_S - STOP_MARGIN_S
    W = Window("s0-redesign-window", config, a.furnace, (CAP_S - STOP_MARGIN_S) / 60, False)

    def measure():
        try:
            device_parts(prep, "xpu", stop_at, out, log)
        finally:
            W.res["measurement"] = log

    def release():
        prep["model"].to("cpu"); prep["L"].to("cpu")

    W.run(measure, release=release, finish=lambda: W.res.update(judgement=judge(out)) if out.exists() else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["refs", "window", "dry", "judge"])
    ap.add_argument("--furnace"); ap.add_argument("--okay", default="", help="the operator's okay for this window, quoted with its time")
    ap.add_argument("--out"); ap.add_argument("--dry-stop-s", type=float, help="dry run only: stop the parts after this many seconds")
    a = ap.parse_args()
    if a.phase == "window" and not (a.furnace and a.okay):
        raise SystemExit("a window needs --furnace and --okay: refused")
    {"refs": phase_refs, "window": phase_window, "dry": phase_dry, "judge": phase_judge}[a.phase](a)


if __name__ == "__main__":
    C.guarded("s0-window", main)
