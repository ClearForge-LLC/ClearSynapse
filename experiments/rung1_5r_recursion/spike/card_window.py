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

A TRAINING window (training=True; architect, PR 6, 2026-12-22) also has three entry conditions, each refused with a
message, for furnace777's card watchdog (FUR-WO-1134, PR 200), which ends a window that overruns or stops beating:
  1. It passes its own max_s and heartbeat_s to Card (never evalrun's 4-hour default), and the training loop calls
     Window.beat() at least every heartbeat_s. A late beat is recorded as an event; the watchdog acts at 3 x heartbeat_s.
  2. The furnace777 export is one taken after PR 200 merged: its evalrun writes a lease (lease_write), has beat(), and its
     Card takes max_s and heartbeat_s. An older copy is refused before anything is taken.
  3. Every process below this one (children, grandchildren) either is a child this window spawned (Window.spawn:
     PR_SET_PDEATHSIG, its own process group, and the GPU lock's fd passed down) or holds the GPU lock's fd. The watchdog
     cannot see a process that does neither, and would start the resident model beside it. Checked at the window's
     start and at every beat; one that fails it ends the window. Every descendant is ended before the card is released,
     because Card.__exit__ starts the unit.
"""
import contextlib
import ctypes
import datetime
import inspect
import threading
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


def _pdeathsig():
    ctypes.CDLL(None).prctl(1, signal.SIGKILL)  # PR_SET_PDEATHSIG: the child dies with this process (as evalrun's server)


def proc_stat(pid):
    """(state, ppid, pgrp, starttime) from /proc/<pid>/stat (fields 3, 4, 5, 22), or None if it is gone."""
    try:
        with open(f"/proc/{pid}/stat") as f:
            st = f.read()
    except OSError:
        return None
    x = st.rsplit(")", 1)[1].split()
    return x[0], int(x[1]), int(x[2]), int(x[19])


def descendants(pid):
    """Every live descendant of pid (children, grandchildren, ...), zombies excluded: a zombie holds no GPU memory."""
    kids = {}
    for d in os.listdir("/proc"):
        if d.isdigit() and (st := proc_stat(int(d))):
            kids.setdefault(st[1], []).append((int(d), st[0]))
    out, todo = [], [pid]
    while todo:
        for c, state in kids.get(todo.pop(), []):
            todo.append(c)
            if state != "Z":
                out.append(c)
    return out


def holds_fd(pid, path):
    """Whether process pid has `path` (resolved) open: for the GPU lock, the fd a spawned child inherits."""
    target = os.path.realpath(path)
    try:
        fds = os.listdir(f"/proc/{pid}/fd")
    except OSError:
        return False
    for fd in fds:
        try:
            if os.readlink(f"/proc/{pid}/fd/{fd}") == target:
                return True
        except OSError:
            pass
    return False


def lease_capable(E):
    """Whether this furnace777 copy's evalrun is FUR-WO-1134's (PR 200): it writes a lease and takes a heartbeat."""
    try:
        params = inspect.signature(E.Card).parameters
    except (TypeError, ValueError):
        return False
    return callable(getattr(E, "lease_write", None)) and callable(getattr(E, "beat", None)) and {"max_s", "heartbeat_s"} <= set(params)


class Window:
    """`run(measure, release, finish)`: measure() inside the window (it fills res["measurement"]); release() always runs
    inside the window after it (frees the card); finish() runs after a confirmed restore, before the final ledger, also
    when the measurement failed."""

    def __init__(self, name, config, furnace, deadline_min, rehearse, training=False, max_s=None, heartbeat_s=None):
        self.name, self.config, self.res, self.ev = name, config, {}, []
        self.deadline_min, self.rehearse = deadline_min, rehearse
        self.training, self.max_s, self.heartbeat_s = training, max_s, heartbeat_s
        self.spawned, self.procs, self.lockfd, self.last_beat, self.beats, self.late = {}, [], None, None, 0, []
        sys.path.insert(0, os.path.join(furnace, "scripts", "user", "inference-eval.d"))
        import evalrun
        self.E = evalrun
        if training:
            for v, what in ((max_s, "max_s"), (heartbeat_s, "heartbeat_s")):
                if v is None:
                    raise SystemExit(f"a training window passes its own {what} to the card watchdog (never evalrun's 4-hour default): refused")
                if not 0 < v < float("inf"):
                    raise SystemExit(f"a training window's {what} is seconds above 0, not {v!r}: refused")
            if heartbeat_s >= max_s:
                raise SystemExit(f"heartbeat_s {heartbeat_s} is not below max_s {max_s}: refused")
            if deadline_min * 60 >= max_s:
                raise SystemExit(f"the in-process deadline ({deadline_min} min) must end the measurement before the watchdog's max_s "
                                 f"({max_s} s): refused")
            src = os.path.realpath(getattr(evalrun, "__file__", "") or "")
            if not src.startswith(os.path.realpath(furnace) + os.sep):
                raise SystemExit(f"the evalrun loaded ({src or 'no file'}) is not the one in {furnace}: refused")
            if not lease_capable(evalrun):
                raise SystemExit(f"the furnace777 copy at {furnace} predates FUR-WO-1134 (PR 200): its evalrun writes no lease "
                                 "and takes no heartbeat, so the watchdog cannot guard the window. Take a copy after the merge: refused")
        config.update(furnace_export=furnace, card=f"evalrun.Card ({os.path.basename(os.path.normpath(furnace))})", deadline_min=deadline_min,
                      rehearsal=rehearse, training=training, **({"max_s": max_s, "heartbeat_s": heartbeat_s} if training else {}))

    def spawn(self, args, **kw):
        """The only way a training window starts a child process: inside the card window, from the main thread (the
        death signal follows the thread that forked). The child dies with this process (PR_SET_PDEATHSIG), leads its own
        process group (ended with the window), and holds the GPU lock's fd, which its own children inherit: the
        watchdog sees the lock held while any of them lives."""
        if {"preexec_fn", "pass_fds", "start_new_session", "process_group"} & set(kw):
            raise ValueError("Window.spawn sets preexec_fn, pass_fds and the session itself")
        if self.lockfd is None:
            raise RuntimeError("Window.spawn starts children only inside a training window's card (it passes the GPU lock's fd)")
        if threading.current_thread() is not threading.main_thread():
            raise RuntimeError("Window.spawn only from the main thread: PR_SET_PDEATHSIG fires when the forking thread exits")
        p = subprocess.Popen(args, preexec_fn=_pdeathsig, pass_fds=(self.lockfd,), start_new_session=True, **kw)
        st = proc_stat(p.pid); self.spawned[p.pid] = st[3] if st else None; self.procs.append(p)
        return p

    def check_children(self):
        """Entry condition 3: every live descendant is a child this window spawned (the same process, by start time) or
        holds the GPU lock's fd."""
        bad = []
        for c in descendants(os.getpid()):
            st = proc_stat(c)
            if not ((c in self.spawned and st is not None and st[3] == self.spawned[c]) or holds_fd(c, self.E.LOCK)):
                bad.append(c)
        if bad:
            raise SystemExit(f"process(es) {bad} below this one neither die with it nor hold the GPU lock's fd: the card watchdog "
                             "cannot see them and would start the resident model beside them. Start children with Window.spawn: refused")

    def end_children(self):
        """Before the card is released and the unit started: every descendant ends. Spawned process groups get TERM, then
        KILL after 10 s; anything still alive below this process is killed by pid. Recorded when there was any."""
        live = descendants(os.getpid())
        if not live:
            return
        for p in self.procs:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(p.pid, signal.SIGTERM)
        for p in self.procs:
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                with contextlib.suppress(ProcessLookupError, PermissionError):
                    os.killpg(p.pid, signal.SIGKILL)
                p.wait()
        left = descendants(os.getpid())
        for c in left:
            with contextlib.suppress(ProcessLookupError):
                os.kill(c, signal.SIGKILL)
        self.event("children-ended", were=live, killed_by_pid=left)

    def beat(self):
        """Call at least every heartbeat_s inside a training window (each optimizer step, at the least)."""
        if not self.training:
            raise RuntimeError("beat() belongs to a training window (one opened with heartbeat_s)")
        now = time.time()
        if self.last_beat is not None and now - self.last_beat > self.heartbeat_s:
            self.late.append(round(now - self.last_beat, 1))
            self.event("heartbeat-late", gap_s=self.late[-1], heartbeat_s=self.heartbeat_s)
        self.check_children()
        if not self.rehearse:  # no lease in a rehearsal: never touch the shared heartbeat (another window's)
            self.E.beat()
        self.last_beat = now; self.beats += 1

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
            if self.training:
                self.check_children()  # before anything is taken
            card = (contextlib.nullcontext() if a_rehearse
                    else E.Card(stop_service=True, rec=rec, max_s=self.max_s, heartbeat_s=self.heartbeat_s) if self.training
                    else E.Card(stop_service=True, rec=rec))
            with card:
                self.event("rehearsal-no-card" if a_rehearse else "card-window-entered", card=dict(rec.get("window", {})), unit=E.unit_state())
                if self.training and not a_rehearse:
                    self.lockfd = card.lockfh.fileno()  # spawned children inherit it
                    self.beat()  # Card beat at the stop; the interval counts from the window's start here too
                signal.signal(signal.SIGALRM, overrun); signal.alarm(int(self.deadline_min * 60))
                try:
                    if a_rehearse:  # sharing the card: stay inside the free memory, as every beside-the-resident run
                        f, tot = torch.xpu.mem_get_info(); torch.xpu.set_per_process_memory_fraction((f - int(0.75 * 2**30)) / tot)
                    measure()
                finally:
                    signal.alarm(0)
                    if self.training:
                        if self.last_beat is not None and time.time() - self.last_beat > self.heartbeat_s:  # the tail gap
                            self.late.append(round(time.time() - self.last_beat, 1))
                            self.event("heartbeat-late", gap_s=self.late[-1], heartbeat_s=self.heartbeat_s, at="window end")
                        self.end_children()  # before the card is released: Card.__exit__ starts the unit
                        self.lockfd = None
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
        if self.training:
            self.res["heartbeat"] = {"beats": self.beats, "late_gaps_s": self.late, "heartbeat_s": self.heartbeat_s, "max_s": self.max_s}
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
