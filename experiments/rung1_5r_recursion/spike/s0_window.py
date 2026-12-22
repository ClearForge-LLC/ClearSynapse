"""SYN-WO-1000 stage 0 redesign: the check window (architect and coordinator, 2026-12-22). Written and tested on the
CPU with fakes; no window may open without Scotty's okay, and none was opened.

One window, the resident model off (card_window.Window), runs on the card, in order, each part twice back to back:
    (c) at (12, 1);  (b) at (12, 1) identity;  (c) at (40, 3).
(c) repeats every step twice back to back (pass 1 and pass 2 of that step, from the same uploaded input), (b) runs the
episode twice back to back. Pass 1 against pass 2 is the card's own repeat noise; each pass against the CPU is the
card's difference; the bars (bars.json, frozen) are judged by s0_analysis's c and b judges. Only metrics leave the
card: each step's outputs are compared with its CPU reference shard as the step finishes (a (40, 3) pass's full outputs
are about 17 GB and are never held). Each part is saved as it finishes; a part that did not finish reads "not run".

Pinned inputs: bars.json and both recorded-state files must have the SHA-256 the power run used (PINNED), or the
window and the judge refuse. The CPU references (phase refs: one shard per step, a manifest with every
shard's SHA-256 and the record's) are checked against the manifest before the card is taken. All model work on the CPU
is done before the card: the model load, the inputs, the references. On the card: the recorded state's upload (once
per cell, about 250 MB in all), the one-step passes with every prefix rebuilt on the card from the uploaded outputs,
and per step the reference shard read from disk and the metrics (on the CPU: the B70 has no native float64).

Stops: between steps the driver stops itself at DRIVER_STOP_S from the moment it has the card (prepare() runs before,
off that clock: about 20 s, 23 s from a cold page cache, measured 2026-12-22), which leaves the rest of CAP_S for
prepare, the release, the unit's start (up to evalrun's 180 s) and the restore probes; s0_supervise.py, a separate
process, is the hard cap at CAP_S from the driver's start, for a driver that cannot stop itself (a hung kernel). The
in-process alarm (card_window.Window's deadline) is set ALARM_MARGIN_S after the driver's own stop, so a step that is
running at the stop finishes and its part is saved; the alarm is for a step that does not. The judge runs after, as
its own step.

Phases
  refs    CPU, before any window: the CPU fp32 one-step outputs of every recorded step at both cells.
  window  --furnace DIR --okay TEXT: the window (start it through s0_supervise.py).
  dry     the same parts on the CPU with no window: checks the pipeline end to end (CPU against itself: zero difference).
  judge   --out DIR: the verdicts of a window's (or a dry run's) saved parts (after the window, never inside it).
"""
import argparse
import contextlib
import copy
import datetime
import json
import os
import time

import torch

import common as C
import s0_analysis as A
from r2_stage0 import ATTN, build, compare, run
from s0_redesign import CELLS, MODULE_INJECT, OUT, injected, loss_step, metric, one_step, setup, sha_file

CAP_S, DRIVER_STOP_S = 600, 300  # the hard cap from the driver's start (architect); the driver's own stop, from the card
ALARM_MARGIN_S = 30  # the alarm after the own stop: far longer than a step (a (40, 3) step, both passes and grading, is 0.9 s in the CPU dry run)
PARTS = [("c", "12x1"), ("b", "12x1"), ("c", "40x3")]
PINNED = {  # what the power run (s0-redesign-...112340813Z) used: its steps ledgers' record_sha256; bars.json as written by
    # the bars ledger (...102253003Z, file mtime 10:23:01.248Z); (b)'s CPU reference as written by ...090546098Z (09:06:00Z)
    "bars.json": "e95e74216994c6f6b73eb16a9437ecb88e51d18ee81cf312ff75e5a5796471d1",
    "steps-12x1.pt": "f1c62235be7c0ae9bd1c11a162c10c214654ffbc5801e30161d119911ebf843a",
    "steps-40x3.pt": "e68d560515dfd0361229ddc2ee844166df2d7a0d35bfdc78ecea188e99ca359f",
    "e2e-12x1-eps0-ref.pt": "1beeb05e1b018d5960f66d84dc2f2d61b4452e617a184e41c57b75aa09a9b764",  # (b)'s CPU reference
}


PINNED_REFS = {  # the manifests of the reference shards (s0-window-20261222T122739619Z), each naming its record's hash
    "12x1": "3ee072e122344168e74ecb6309f1e7a352926c50d77cf4c61e8ff7fbab951988",
    "40x3": "765d3dbcef1f391e50a59956d36753dc17d0f2ae22eaa7e32c812d4bd58814fe",
}
SUPERVISOR_ENV = "S0_SUPERVISOR_PID"  # set by s0_supervise for its driver: a window runs only under the hard cap


def part_name(kind, cell):
    return f"{kind}-{cell}"


def check_pins():
    for f, want in PINNED.items():
        got = sha_file(OUT / f)
        if got != want:
            raise SystemExit(f"{f} has SHA-256 {got[:12]}..., not the {want[:12]}... the power run used: refused")


def refs_dir(cell):
    return OUT / f"window-refs-{cell}"


def check_refs(cell):
    """The reference shards of a cell: the pinned manifest, made from the pinned record, every shard as it says.
    Returns the manifest's SHA-256 (recorded in the window's config)."""
    d = refs_dir(cell)
    if sha_file(d / "manifest.json") != PINNED_REFS[cell]:
        raise SystemExit(f"{d.name}/manifest.json is not the pinned one: refused")
    man = json.loads((d / "manifest.json").read_text())
    if man["record_sha256"] != PINNED[f"steps-{cell}.pt"]:
        raise SystemExit(f"{d.name} was not made from the pinned record: refused")
    for name, want in man["shards"].items():
        if sha_file(d / name) != want:
            raise SystemExit(f"{d.name}/{name} differs from its manifest: refused")
    return sha_file(d / "manifest.json")


def sync(dev):
    if dev == "xpu":
        torch.xpu.synchronize()


def upload(rec, dev):
    """The recorded state on dev, once: each step's input, cotangents and outputs (the outputs build the prefixes)."""
    mv = lambda t: None if t is None else t.to(dev)  # noqa: E731
    steps = [{**st, "x": mv(st["x"]), "g": [mv(g) for g in st["g"]], "out": [mv(o) for o in st["out"]]} for st in rec["steps"]]
    return steps, {"hs": rec["lm"]["hs"].to(dev)}, rec["y"].to(dev)


def steps(model, L, up, stop_at, each):
    """Every recorded step's one-step outputs and VJPs, then the loss step, each handed to each(k, outputs) as soon as
    it is computed; every prefix is rebuilt from the same role's earlier recorded outputs (s0_redesign.prefixes, on the
    device). Stops between steps once stop_at has passed. Returns whether every step ran."""
    sts, lm, y = up; hist = {"sender": [], "receiver": []}
    for k, st in enumerate(sts + [None]):
        if time.time() > stop_at:
            return False
        if st:
            h = hist[st["role"]]
            pre = None if not h else [torch.cat([o[j] for o in h], -2) for j in range(1, len(st["out"]))]
            assert (0 if pre is None else pre[0].shape[-2]) == st["prefix_len"], "prefix length mismatch"
            each(k, lambda: one_step(model, L, st, pre)); h.append(st["out"])
        else:
            each(k, lambda: loss_step(model, lm, y))
    return True


def cpu(o):
    return {q: v.detach().to("cpu") for q, v in o.items()}


def phase_refs(a):
    """The CPU reference one-step outputs, one shard per step (never all in memory), and their manifest."""
    check_pins(); model, full, masked, y, L = setup(1e-3); led = {}
    for cell in CELLS:
        d = refs_dir(cell); d.mkdir(parents=True, exist_ok=True); shards = {}; t0 = time.time()

        def each(k, f):
            name = f"{k:04d}.pt"; torch.save(cpu(f()), d / name); shards[name] = sha_file(d / name)
        rec_file = OUT / f"steps-{cell}.pt"
        steps(model, L, upload(torch.load(rec_file), "cpu"), float("inf"), each)
        (d / "manifest.json").write_text(json.dumps({"record_sha256": sha_file(rec_file), "shards": shards}, indent=1))
        led[cell] = {"steps": len(shards), "secs": round(time.time() - t0, 1), "manifest_sha256": sha_file(d / "manifest.json"),
                     "bytes": sum((d / n).stat().st_size for n in shards)}
    C.ledger("s0-window-refs", {"device": "cpu", "dtype": "fp32", "attn": ATTN, "threads": 16, "pinned": PINNED}, led)


def prepare():
    """Everything the CPU does, before the card: the pins and reference shards checked, the model, the (c) links and
    records, the (b) inputs and links (a fresh copy of the links per pass)."""
    check_pins(); manifests = {cell: check_refs(cell) for cell in CELLS}
    model, full, masked, y, L = setup(1e-3)
    import s0_redesign as R
    b = build(R.TOK, model, R.SCALE, 0.0)
    return {"model": model, "L": L, "records": {c: torch.load(OUT / f"steps-{c}.pt") for c in CELLS}, "b": b, "manifests": manifests}


def c_part(model, L, up, cell, stop_at):
    """(c) on the device: every step twice back to back; per step, each pass against its CPU reference shard and pass 2
    against pass 1. Only the metrics are kept."""
    d, rows = refs_dir(cell), []

    def each(k, f):
        o1 = cpu(f()); o2 = cpu(f()); r = torch.load(d / f"{k:04d}.pt")
        rows.append({"i": k, "pass1": {q: metric(o1[q], r[q]) for q in r}, "pass2": {q: metric(o2[q], r[q]) for q in r},
                     "repeat": {q: metric(o2[q], o1[q]) for q in r}})
    done = steps(model, L, up, stop_at, each)
    return rows, done


def device_parts(prep, dev, stop_at, out, log):
    """The parts in order on dev, each saved as it finishes (a stopped part is saved unfinished; a later one not run)."""
    out.mkdir(parents=True, exist_ok=True); model, L = prep["model"], prep["L"]
    t0 = time.time(); model.to(dev); L.to(dev); sync(dev); log["model_to_device_s"] = round(time.time() - t0, 1)
    for kind, cell in PARTS:
        name = part_name(kind, cell); t1 = time.time()
        if time.time() > stop_at:
            log[name] = "not run (the driver's own stop)"; continue
        if kind == "c":
            up = upload(prep["records"][cell], dev); sync(dev); log[f"upload-{cell}_s"] = round(time.time() - t1, 2)
            res, done = c_part(model, L, up, cell, stop_at); del up
        else:
            it, scale, full, masked, y, L0 = prep["b"]
            res = [run(model, copy.deepcopy(L0), full, masked, y, dev, cell=CELLS["12x1"]) for _ in range(2)]  # fresh links per pass
            done = True
        sync(dev)
        torch.save({"finished": done, "result": res}, out / f"{name}.pt")
        log[name] = {"finished": done, "secs": round(time.time() - t1, 1)}
        (out / "parts.json").write_text(json.dumps(log, indent=1))


def judge(out):
    """Verdicts from the saved parts against the frozen bars. A part not saved, saved unfinished, or not the length of
    its bars reads "not run"; a judged part with no informative quantity reads "uninformative"."""
    check_pins(); bars = json.loads((OUT / "bars.json").read_text()); res = {}
    for kind, cell in PARTS:
        name = part_name(kind, cell); f = out / f"{name}.pt"
        saved = torch.load(f) if f.exists() else None
        if kind == "c":
            b = bars["c"][cell]
            if saved is None or not saved["finished"] or len(saved["result"]) != len(b):
                for n in (1, 2):
                    res[f"{name}-pass{n}"] = {"verdict": "not run", "saved_unfinished": saved is not None}
                continue
            for n in (1, 2):
                rows = [{"i": r["i"], "role": bb["role"], "link": bb["link"], "m": r[f"pass{n}"]} for r, bb in zip(saved["result"], b)]
                j = A.c_judge(b, rows)
                res[f"{name}-pass{n}"] = {**j, "verdict": "uninformative" if j["judged"] == 0 else "pass" if j["pass"] else "FAIL"}
            res[f"repeat-{name}"] = repeat_c(saved["result"], b)
        else:
            if saved is None or not saved["finished"]:
                for n in (1, 2):
                    res[f"{name}-pass{n}"] = {"verdict": "not run", "saved_unfinished": saved is not None}
                continue
            bref = A.e2e("12x1", "ref", 0.0)
            for n in (1, 2):
                res[f"{name}-pass{n}"] = A.b_judge(bars["b"]["0"], saved["result"][n - 1], bref)
            res[f"repeat-{name}"] = {k: v["rel_l2"] for k, v in compare(saved["result"][1], saved["result"][0]).items() if not k.startswith("_")}
    return res


def repeat_c(rows, bars):
    """Pass 2 against pass 1, per quantity: the largest rel, and the largest rel over the CPU jitter's own (bar / margin)."""
    out = {}
    for row, b in zip(rows, bars):
        for q, m in row["repeat"].items():
            jit = None if b["bar"].get(q) is None else b["bar"][q] / A.BAR_MARGIN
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
    """The parts on the CPU with no window. Against itself the difference is zero by construction; with --inject, a
    planted error (s0_redesign.MODULE_INJECT) runs through the same pipeline and judge, which shows the driver's power."""
    t0 = time.time(); prep = prepare(); out = OUT / f"dry-{stamp()}{'-' + a.inject if a.inject else ''}"; log = {}
    with injected(prep["model"], f"inject:{a.inject}") if a.inject else contextlib.nullcontext():
        device_parts(prep, "cpu", t0 + (a.dry_stop_s or float("inf")), out, log)
    res = judge(out)
    C.ledger("s0-window-dry", {"device": "cpu", "out": str(out), "pinned": PINNED, "refs_manifests": prep["manifests"],
                               "dry_stop_s": a.dry_stop_s, "inject": a.inject}, {"parts": log, "judgement": res})
    print(json.dumps(C._clean({k: v.get("verdict", "summary") for k, v in res.items()}), indent=1))


def phase_judge(a):
    C.ledger("s0-window-judge", {"out": a.out, "pinned": PINNED}, judge(OUT / a.out))


def phase_window(a):
    from card_window import Window
    t0 = time.time(); prep = prepare(); prepare_s = round(time.time() - t0, 1); name = f"window-{stamp()}"; out = OUT / name; log = {}
    config = {"parts": [part_name(*p) for p in PARTS], "cap_s": CAP_S, "driver_stop_s": DRIVER_STOP_S, "alarm_margin_s": ALARM_MARGIN_S,
              "prepare_s": prepare_s, "device": "xpu", "dtype": "fp32", "attn": ATTN, "pinned": PINNED,
              "refs_manifests": prep["manifests"], "out": str(out), "okay": a.okay}
    W = Window("s0-redesign-window", config, a.furnace, (DRIVER_STOP_S + ALARM_MARGIN_S) / 60, False)

    def measure():  # the driver's own stop counts from here: the card is taken
        stop_at = time.time() + DRIVER_STOP_S
        try:
            device_parts(prep, "xpu", stop_at, out, log)
        finally:
            W.res["measurement"] = log

    def release():
        prep["model"].to("cpu"); prep["L"].to("cpu")

    W.run(measure, release=release)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["refs", "window", "dry", "judge"])
    ap.add_argument("--furnace"); ap.add_argument("--okay", default="", help="the operator's okay for this window, quoted with its time")
    ap.add_argument("--out"); ap.add_argument("--dry-stop-s", type=float, help="dry run only: stop the parts after this many seconds")
    ap.add_argument("--inject", choices=sorted(MODULE_INJECT), help="dry run only: a planted error through the whole pipeline")
    a = ap.parse_args()
    if a.phase == "window" and not (a.furnace and a.okay):
        raise SystemExit("a window needs --furnace and --okay: refused")
    if a.phase == "window" and os.environ.get(SUPERVISOR_ENV) != str(os.getppid()):
        raise SystemExit("a window runs only as s0_supervise.py's driver (the hard cap): refused")
    {"refs": phase_refs, "window": phase_window, "dry": phase_dry, "judge": phase_judge}[a.phase](a)


if __name__ == "__main__":
    C.guarded("s0-window", main)
