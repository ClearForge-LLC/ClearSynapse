"""One card window for a SYN-WO-1000 measurement on the B70, with the resident model off: furnace777's own `evalrun.Card`
(FUR-WO-1101 / 1103 / 1111), used unmodified from a read-only export of furnace777 (outside any git tree). Card takes
the 1101 GPU lock first, refuses a failed unit, spaces windows by the unit's start limit, stops and starts the unit
through polkit, and starts it again on every exit path. furnace-inference-bench.timer (a forge user timer that takes
the same lock) is paused for the window if its next firing could fall inside it.

A deadline (SIGALRM) raises only when Python regains control: it cannot cut a running backward or a hung kernel
short, and a SIGKILL of this process leaves the unit stopped (nothing outside restarts it; the watchdog for that is
FUR-WO-1134). After the window: the unit active, /health 200 {"status": "ok"}, the authenticated /v1/models answering
(401: a completion needs the API key, which forge must not read), probed again 20 s later (the service's model load),
and the card's free memory recorded (not gated). TERM, INT and HUP are ignored during that check (at most 320 s).
Every event goes into the run's ledger entry as it happens, with UTC timestamps; a crash keeps them (common.guarded).
On a restore that is not confirmed the process writes its ledger and exits 3 at once.
"""
import contextlib
import datetime
import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request

import torch
import common as C

TIMER = "furnace-inference-bench.timer"


def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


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


class Window:
    """`run(measure, release, finish)`: measure() inside the window (it fills res["measurement"]); release() always runs
    inside the window after it (frees the card); finish() runs after a confirmed restore, before the final ledger, also
    when the measurement failed."""

    def __init__(self, name, config, furnace, deadline_min, rehearse):
        self.name, self.config, self.res, self.ev = name, config, {}, []
        self.deadline_min, self.rehearse = deadline_min, rehearse
        sys.path.insert(0, os.path.join(furnace, "scripts", "user", "inference-eval.d"))
        import evalrun
        self.E = evalrun
        config.update(furnace_export=furnace, card="evalrun.Card (furnace777 c705ab3)", deadline_min=deadline_min, rehearsal=rehearse)

    def event(self, what, **kw):
        self.ev.append({"utc": utc(), "event": what, **kw})
        print("[window]", self.ev[-1], flush=True)
        C.ledger(self.name, self.config, {"events": self.ev, **self.res}, status="in-progress")

    def run(self, measure, release, finish=lambda: None):
        E, a_rehearse = self.E, self.rehearse
        pre = {"unit": E.unit_state(), "health": http_code("http://127.0.0.1:880/health"), "b70_free_gib": round(torch.xpu.mem_get_info()[0] / 2**30, 2)}
        self.event("preflight", **pre)
        if pre["unit"] != "active":
            raise SystemExit("the unit is not active before the window: nothing taken")
        nxt = timer_next_s(); paused = False
        if a_rehearse:
            self.event("rehearsal-no-window", next_bench_firing_in_s=None if nxt is None else round(nxt))
        elif nxt is not None and nxt < (self.deadline_min + 10) * 60:
            p = user_systemctl("stop", TIMER); paused = p.returncode == 0
            self.event("bench-timer-paused" if paused else "bench-timer-pause-FAILED", next_firing_in_s=round(nxt), stderr=p.stderr.strip()[:200])
            if not paused:
                raise SystemExit("could not pause the bench timer: no window")
        elif nxt is None:
            raise SystemExit("could not read the bench timer's next firing: no window")
        else:
            self.event("bench-timer-not-paused", reason="its next firing is after the window can end", next_firing_in_s=round(nxt))

        def overrun(*_):
            raise TimeoutError(f"measurement overran the {self.deadline_min} min deadline")
        rec, err = {}, None
        try:
            with (contextlib.nullcontext() if a_rehearse else E.Card(stop_service=True, rec=rec)):
                self.event("rehearsal-no-card" if a_rehearse else "card-window-entered", card=dict(rec.get("window", {})), unit=E.unit_state())
                signal.signal(signal.SIGALRM, overrun); signal.alarm(int(self.deadline_min * 60))
                try:
                    if a_rehearse:  # sharing the card: stay inside the free memory, as every beside-the-resident run
                        f, tot = torch.xpu.mem_get_info(); torch.xpu.set_per_process_memory_fraction((f - int(0.75 * 2**30)) / tot)
                    measure()
                finally:
                    signal.alarm(0)
                    release()
                    torch.xpu.synchronize(); torch.xpu.empty_cache()
                self.event("measurement-done-releasing", **self.res.get("measurement", {}))
            self.event("rehearsal-done" if a_rehearse else "card-window-exited", card=dict(rec.get("window", {})))
        except BaseException as e:  # noqa: BLE001 - the restore below is confirmed whatever happened; re-raised after it
            err = e
            self.event("window-ended-with-error", error=f"{type(e).__name__}: {e}"[:400], card=dict(rec.get("window", {})))
        finally:
            if paused:
                p = user_systemctl("start", TIMER)
                self.event("bench-timer-resumed" if p.returncode == 0 else "bench-timer-resume-FAILED", stderr=p.stderr.strip()[:200])
        # ---- after the window: the restore, confirmed --------------------------------------------------------------------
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
        self.res["restore"] = {"unit": unit, "health": health, "v1_models_status": models, "confirmed": ok,
                               "b70_free_gib_after": free, "seconds_to_first_ok": first_ok_s}
        self.event("restore-confirmed" if ok else "RESTORE-NOT-CONFIRMED", **self.res["restore"])
        if not ok:
            C.ledger(self.name, self.config, {"events": self.ev, **self.res}, status="restore-not-confirmed")
            os._exit(3)  # RESTORE NOT CONFIRMED: the driver notifies the architect at once
        finish()  # after a confirmed restore, whether or not the measurement succeeded (it must cope with no measurement)
        C.ledger(self.name, self.config, {"events": self.ev, **self.res}, status="completed" if err is None else "measurement-failed")
        if err is not None:
            raise err
