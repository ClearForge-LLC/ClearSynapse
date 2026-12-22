"""SYN-WO-1000: the hard cap on a check window, outside the driver process (coordinator, 2026-12-22).

Starts the driver in its own process group and waits. At cap_s from the driver's start it ends the group (TERM, then
KILL after grace_s) and waits until no member of the group is left (a process stuck in the kernel on a hung card may
never go: then it starts nothing, records DRIVER-UNKILLABLE and exits 3). Then, and also after a driver that exited
by itself if the unit is not active:
  - waits for the GPU lock to be free and holds it, as evalrun's Card does for its start;
  - starts the unit if it is inactive, writing evalrun's start stamp first, as Card does (its start-limit spacing);
    a failed unit is not started (evalrun refuses one too): that is the operator's;
  - after a cap, or after it had to start the unit itself (a driver that died left both down), resumes the bench timer
    if it was active before; otherwise the driver's own exit resumed it, or the operator stopped it;
  - confirms the service as the window's own restore does (card_window.service_probe, then again 20 s later).
The supervisor runs no device code and holds no GPU memory, so a hung kernel in the driver cannot hang it. It never
starts the unit while another process holds the GPU lock: it records that and exits 3. It ignores TERM and HUP (a
closed terminal must not leave the driver uncapped); every wait in it is bounded.
Everything goes into one ledger entry (s0-supervise); its status carries the driver's outcome (completed only for a
driver that exited 0). Exit 0: the service confirmed; 3: not confirmed, or nothing started (tell the operator).

Usage: python s0_supervise.py --furnace DIR -- python s0_window.py window --furnace DIR --okay "..."
"""
import argparse
import contextlib
import fcntl
import glob
import os
import signal
import subprocess
import sys
import time

import card_window as CW
import common as C
from s0_window import CAP_S, SUPERVISOR_ENV


def group_alive(pgid):
    """Whether any process of the group is still running (a zombie holds nothing: it is not counted)."""
    for st in glob.glob("/proc/[0-9]*/stat"):
        with contextlib.suppress(OSError):
            f = open(st).read().rsplit(")", 1)[1].split()
            if int(f[2]) == pgid and f[0] != "Z":
                return True
    return False


def supervise(argv, E, cap_s=CAP_S, grace_s=10, lock_wait_s=120, health_wait_s=300, settle_s=20, gone_wait_s=60):
    ev = []

    def event(what, **kw):
        ev.append({"utc": CW.utc(), "event": what, **kw}); print("[supervise]", ev[-1], flush=True)
    timer_before = CW.user_systemctl("is-active", CW.TIMER).stdout.strip()
    t0 = time.time(); p = subprocess.Popen(argv, start_new_session=True, env={**os.environ, SUPERVISOR_ENV: str(os.getpid())})
    event("driver-started", pid=p.pid, cap_s=cap_s, timer_before=timer_before)
    capped = False
    try:
        event("driver-exited", code=p.wait(timeout=cap_s), after_s=round(time.time() - t0, 1))
    except subprocess.TimeoutExpired:
        capped = True; event("cap-reached", after_s=round(time.time() - t0, 1))
        with contextlib.suppress(ProcessLookupError):
            os.killpg(p.pid, signal.SIGTERM)
        try:
            p.wait(timeout=grace_s); how = "TERM"
        except subprocess.TimeoutExpired:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(p.pid, signal.SIGKILL)
            how = "KILL"
            with contextlib.suppress(subprocess.TimeoutExpired):
                p.wait(timeout=gone_wait_s)
        event("driver-ended", by=how, code=p.returncode)
    with contextlib.suppress(ProcessLookupError):  # any member of its group still alive (a grandchild on the card)
        os.killpg(p.pid, signal.SIGKILL)
    t1 = time.time()
    while (p.poll() is None or group_alive(p.pid)) and time.time() - t1 < gone_wait_s:
        time.sleep(0.2)
    res, status, started = {"capped": capped, "driver_exit": p.returncode}, None, False
    if p.poll() is None or group_alive(p.pid):
        event("DRIVER-UNKILLABLE", waited_s=round(time.time() - t1, 1)); status = "driver-unkillable"
    elif capped or E.unit_state() != "active":
        with open(E.LOCK, "a") as fh:
            t1 = time.time()
            while True:
                try:
                    fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB); break
                except BlockingIOError:
                    if time.time() - t1 > lock_wait_s:
                        event("LOCK-STILL-HELD", waited_s=round(time.time() - t1, 1), lock=E.LOCK)
                        status = "restore-blocked-lock-held"; break
                    time.sleep(1)
            if status is None:
                event("lock-taken", waited_s=round(time.time() - t1, 1))
                if E.unit_state() == "failed":
                    event("UNIT-FAILED-NOT-STARTED"); status = "restore-refused-unit-failed"
                elif E.unit_state() != "active":
                    with open(E.STAMP, "w") as f:  # a start is spent once its job is queued: the stamp first, under the lock
                        f.write("%f" % time.time())
                    ok = subprocess.run([E.SYSTEMCTL, "start", E.UNIT]).returncode == 0; started = True
                    st, t2 = E.unit_state(), time.time()
                    while st == "activating" and time.time() - t2 < E.ACTIVATING_S:
                        time.sleep(2); st = E.unit_state()
                    event("unit-started" if ok and st == "active" else "UNIT-START-FAILED", state=st)
                else:
                    event("unit-already-active")
    if (capped or started) and status != "driver-unkillable" and timer_before == "active" and CW.user_systemctl("is-active", CW.TIMER).stdout.strip() != "active":
        q = CW.user_systemctl("start", CW.TIMER)
        event("bench-timer-resumed" if q.returncode == 0 else "bench-timer-resume-FAILED", stderr=q.stderr.strip()[:200])
    ok = False
    if status is None:
        t3 = time.time()
        while True:
            unit, health, models, ok = CW.service_probe(E)
            if ok or time.time() - t3 >= health_wait_s:
                break
            time.sleep(3)
        if ok:
            time.sleep(settle_s)  # the service's model load onto the card; the verdict is this later probe
            unit, health, models, ok = CW.service_probe(E)
        res["restore"] = {"unit": unit, "health": health, "v1_models_status": models, "confirmed": ok}
        event("restore-confirmed" if ok else "RESTORE-NOT-CONFIRMED", **res["restore"])
        status = ("capped-restored" if capped else "completed" if p.returncode == 0 else f"driver-exit-{p.returncode}") if ok else "restore-not-confirmed"
    C.ledger("s0-supervise", {"argv": argv, "cap_s": cap_s, "grace_s": grace_s, "lock": E.LOCK, "unit": E.UNIT},
             {"events": ev, **res}, status=status)
    return 0 if ok else 3


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--furnace", required=True); ap.add_argument("argv", nargs="+")
    a = ap.parse_args()
    sys.path.insert(0, os.path.join(a.furnace, "scripts", "user", "inference-eval.d"))
    import evalrun

    def go():
        signal.signal(signal.SIGTERM, signal.SIG_IGN); signal.signal(signal.SIGHUP, signal.SIG_IGN)
        return supervise(a.argv, evalrun)
    sys.exit(C.guarded("s0-supervise", go))


if __name__ == "__main__":
    main()
