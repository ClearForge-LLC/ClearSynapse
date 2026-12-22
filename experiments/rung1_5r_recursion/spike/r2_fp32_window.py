"""SYN-WO-1000 spike round 2, step 2 (§10.2): the fp32 backward for the largest cell (m=80, r=3) on the B70.

fp32 weights (~9.4 GiB) do not fit beside the resident model (7.7 GiB free), so this one measurement runs inside a card
window: Scotty's okay of 2026-12-22 01:38Z, for this measurement only. The window is furnace777's own `evalrun.Card`
(FUR-WO-1101 / 1103 / 1111), used unmodified from a read-only export of furnace777 at --furnace (outside any git tree):
the 1101 GPU lock taken first; a failed unit refused; windows spaced by the unit's start limit; the unit stopped through
polkit and started again on every exit path. furnace-inference-bench.timer (a forge user timer that takes the same lock)
is paused for the window if its next firing could fall inside it.

Everything slow happens before the window: the fp32 model is loaded and the RMS scale calibrated on the CPU. Inside:
model to xpu, one episode at (80, 3) in ckpt mode, one backward, peak memory and times, model freed. A deadline (SIGALRM)
raises only when Python regains control: it cannot cut a running backward or a hung kernel short, and a SIGKILL of
this process leaves the unit stopped (nothing outside restarts it). After the window: the unit active, /health 200
{"status": "ok"}, the authenticated /v1/models answering (401: a completion needs the API key, which forge must not
read), probed again 20 s later (the service's model load), and the card's free memory recorded (not gated). TERM, INT
and HUP are ignored during that check (at most 320 s). Every event goes into this run's ledger entry as it happens,
with UTC timestamps; a crash keeps them (common.guarded).
"""
import argparse
import contextlib
import json
import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
import datetime
import torch
import common as C
import xpu_attn  # noqa: F401 - registers "eager_decomposed" (the B70's fp32 softmax backward is broken)
from clearsynapse import paths
from clearsynapse.capture import CaptureWriter, verify
from rounds import Links, episode
from q3_memory import calib_scale

TIMER = "furnace-inference-bench.timer"
EV = []  # the window's event log, written to the ledger after every event


def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def event(what, **kw):
    EV.append({"utc": utc(), "event": what, **kw})
    print("[window]", EV[-1], flush=True)
    C.ledger("r2-fp32-window", CONFIG, {"events": EV, **RES}, status="in-progress")


def http_code(url):
    try:
        with urllib.request.urlopen(url, timeout=10) as r:
            return r.status, r.read(200).decode(errors="replace")
    except urllib.error.HTTPError as e:
        return e.code, ""
    except Exception as e:  # noqa: BLE001 - a refused connection is a result here
        return None, f"{type(e).__name__}: {e}"


def user_systemctl(*args):
    env = {**os.environ, "XDG_RUNTIME_DIR": f"/run/user/{os.getuid()}"}
    return subprocess.run(["systemctl", "--user", *args], capture_output=True, text=True, env=env)


def timer_next_s():
    """Seconds until the bench timer's next firing (None if it has none). Its RandomizedDelaySec is already applied."""
    p = user_systemctl("show", TIMER, "-p", "NextElapseUSecRealtime", "--value", "--timestamp=unix")
    v = p.stdout.strip().lstrip("@")
    return float(v) - time.time() if p.returncode == 0 and v.replace(".", "").isdigit() else None


CONFIG, RES = {}, {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--furnace", required=True, help="read-only export of furnace777 (for evalrun.Card)")
    ap.add_argument("--block", type=int, default=16); ap.add_argument("--deadline-min", type=float, default=12)
    ap.add_argument("--cell", default="80x3"); ap.add_argument("--attn", default="eager_decomposed")
    ap.add_argument("--rehearse", action="store_true", help="no window: bf16 beside the resident model, the same code otherwise")
    a = ap.parse_args(); m, r = map(int, a.cell.split("x")); dtype = "bf16" if a.rehearse else "fp32"
    sys.path.insert(0, os.path.join(a.furnace, "scripts", "user", "inference-eval.d"))
    import evalrun as E
    CONFIG.update(cell=a.cell, attn=a.attn, mode="ckpt", block=a.block, dtype=dtype, rehearsal=a.rehearse, device="xpu", links="identity", capture="on (training hops, F-9)",
                  deadline_min=a.deadline_min, furnace_export=a.furnace, card="evalrun.Card (furnace777 c705ab3)", okay="Scotty, 2026-12-22 01:38Z, step 2 only")
    # ---- before the window: everything slow --------------------------------------------------------------------------
    tok, model = C.load("cpu", dtype)
    model.set_attn_implementation(a.attn)
    items = C.synth_items(0, 8); it = items[1]
    scale, _, _ = calib_scale(tok, model, items, "cpu")
    full = C.prefill_ids(tok, it["q"], "cot", "cpu"); masked = C.prefill_ids(tok, C.mask_q(it["q"]), "cot", "cpu")
    y = tok(" " + it["gold"], return_tensors="pt", add_special_tokens=False).input_ids
    CONFIG.update(item=it["id"], scale=scale)
    rid = f"r2-fp32-window-m{m}-r{r}-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}"
    cap = CaptureWriter(paths.run_dir() / "capture", rid, content_class="synthetic", model_id=paths.model_id(),
                        model_revision=paths.model_revision(), adapter_id="identity-links", topk_fn=C.topk_shadow(tok, model))
    CONFIG["capture_run"] = rid
    pre = {"unit": E.unit_state(), "health": http_code("http://127.0.0.1:880/health"), "b70_free_gib": round(torch.xpu.mem_get_info()[0] / 2**30, 2)}
    event("preflight", **pre)
    if pre["unit"] != "active":
        raise SystemExit("the unit is not active before the window: nothing taken")
    nxt = timer_next_s(); paused = False
    if a.rehearse:
        event("rehearsal-no-window", next_bench_firing_in_s=None if nxt is None else round(nxt))
    elif nxt is not None and nxt < (a.deadline_min + 10) * 60:
        p = user_systemctl("stop", TIMER); paused = p.returncode == 0
        event("bench-timer-paused" if paused else "bench-timer-pause-FAILED", next_firing_in_s=round(nxt), stderr=p.stderr.strip()[:200])
        if not paused:
            raise SystemExit("could not pause the bench timer: no window")
    elif nxt is None:
        raise SystemExit("could not read the bench timer's next firing: no window")
    else:
        event("bench-timer-not-paused", reason="its next firing is after the window can end", next_firing_in_s=round(nxt))

    def overrun(*_):
        raise TimeoutError(f"measurement overran the {a.deadline_min} min deadline")
    rec, err = {}, None
    try:
        with (contextlib.nullcontext() if a.rehearse else E.Card(stop_service=True, rec=rec)):
            event("rehearsal-no-card" if a.rehearse else "card-window-entered", card=dict(rec.get("window", {})), unit=E.unit_state())
            signal.signal(signal.SIGALRM, overrun); signal.alarm(int(a.deadline_min * 60))
            try:
                if a.rehearse:  # sharing the card: stay inside the free memory, as every beside-the-resident run
                    f, tot = torch.xpu.mem_get_info(); torch.xpu.set_per_process_memory_fraction((f - int(0.75 * 2**30)) / tot)
                t0 = time.time(); model.to("xpu"); torch.xpu.synchronize(); to_s = time.time() - t0
                torch.xpu.reset_peak_memory_stats(); free0 = torch.xpu.mem_get_info()[0]
                torch.manual_seed(0); L = Links(model.config.hidden_size, scale).to("xpu")
                t1 = C.now("xpu")
                out = episode(model, L, full.to("xpu"), masked.to("xpu"), m, r, mode="ckpt", cap=cap, task_id=it["id"], y_ids=y.to("xpu"), block=a.block)
                t2 = C.now("xpu"); out["loss"].backward(); t3 = C.now("xpu")
                g = L.r_in.w2.weight.grad
                RES.update(measurement={
                    "peak_alloc_gib": round(torch.xpu.max_memory_allocated() / 2**30, 2), "reserved_gib": round(torch.xpu.memory_reserved() / 2**30, 2),
                    "driver_free_drop_gib": round((free0 - torch.xpu.mem_get_info()[0]) / 2**30, 2), "total_gib": round(torch.xpu.mem_get_info()[1] / 2**30, 2),
                    "model_to_xpu_s": round(to_s, 1), "fwd_s": round(t2 - t1, 1), "bwd_s": round(t3 - t2, 1), "loss": float(out["loss"].detach()),
                    "r_in.w2_grad_norm": float(g.double().norm()),
                    "link_weight_grad_norms": {n: float(p.grad.double().norm()) for n, p in L.named_parameters() if p.grad is not None and n.endswith("weight")}, "grads_finite": all(bool(torch.isfinite(p.grad).all()) for p in L.parameters() if p.grad is not None),
                    "hops": out["hops"], "receiver_len": out["receiver_len"], "sender_len": out["sender_len"]})
            finally:
                signal.alarm(0)
                model.to("cpu"); L = out = g = None
                torch.xpu.synchronize(); torch.xpu.empty_cache()
            event("measurement-done-releasing", **RES.get("measurement", {}))
        event("rehearsal-done" if a.rehearse else "card-window-exited", card=dict(rec.get("window", {})))
    except BaseException as e:  # noqa: BLE001 - the restore below is confirmed whatever happened; re-raised after it
        err = e
        event("window-ended-with-error", error=f"{type(e).__name__}: {e}"[:400], card=dict(rec.get("window", {})))
    finally:
        if paused:
            p = user_systemctl("start", TIMER)
            event("bench-timer-resumed" if p.returncode == 0 else "bench-timer-resume-FAILED", stderr=p.stderr.strip()[:200])
    # ---- after the window: the restore, confirmed ------------------------------------------------------------------------
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):  # Card's handlers would sys.exit() out of the check
        signal.signal(sig, signal.SIG_IGN)

    def probe():
        u, h, mo = E.unit_state(), http_code("http://127.0.0.1:880/health"), http_code("http://127.0.0.1:880/v1/models")[0]
        return u, h, mo, (u == "active" and h[0] == 200 and '"ok"' in h[1] and mo == 401)
    t0 = time.time()
    while True:
        unit, health, models, ok = probe()
        if ok or time.time() - t0 >= 300:
            break
        time.sleep(3)
    first_ok_s = round(time.time() - t0, 1)
    if ok:
        time.sleep(20)  # the service's model load onto the card; the verdict is this later probe
        unit, health, models, ok = probe()
    try:
        free = round(torch.xpu.mem_get_info()[0] / 2**30, 2)
    except Exception as e:  # noqa: BLE001 - the verdict must be written whatever the card's state
        free = f"unreadable: {type(e).__name__}: {e}"[:200]
    RES["restore"] = {"unit": unit, "health": health, "v1_models_status": models, "confirmed": ok,
                      "b70_free_gib_after": free, "seconds_to_first_ok": first_ok_s}
    event("restore-confirmed" if ok else "RESTORE-NOT-CONFIRMED", **RES["restore"])
    if not ok:
        C.ledger("r2-fp32-window", CONFIG, {"events": EV, **RES}, status="restore-not-confirmed")
        os._exit(3)  # RESTORE NOT CONFIRMED: the driver notifies the architect at once
    cap.close(); vr = verify(paths.run_dir() / "capture", rid)
    RES["capture_verify"] = {"ok": vr.ok, "records_verified": vr.records_verified, "sealed": vr.sealed, "problems": vr.problems[:5], "seal_sha256": vr.seal_sha256}
    C.ledger("r2-fp32-window", CONFIG, {"events": EV, **RES}, status="completed" if err is None else "measurement-failed")
    if err is not None:
        raise err


if __name__ == "__main__":
    C.guarded("r2-fp32-window", main)
