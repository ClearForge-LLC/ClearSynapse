"""card_window.Window with fakes, CPU: no card, no service, no network, no subprocess. Every outside effect (evalrun's
Card and unit_state, systemctl, HTTP probes, time, signals, torch.xpu, the ledger, os._exit) is replaced; any real
subprocess or HTTP call raises. Checks the take-down and restore order, the hard exit on an unconfirmed restore, and
that a failed measurement still releases, restores and records."""
import sys
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "rung1_5r_recursion" / "spike"))
import card_window as W  # noqa: E402


class Exit3(BaseException):
    pass


class World:
    """The fake outside world: unit state, probes, clock, calls."""

    def __init__(self, unit="active", timer_next=10_000.0, stop_ok=True, health_ok=(True, True), models=401):
        self.unit, self.timer_next, self.stop_ok, self.models = unit, timer_next, stop_ok, models
        self.health_ok = list(health_ok)  # one verdict per restore probe round; the last one repeats
        self.calls, self.ledgers, self.signals, self.alarms, self.sleeps, self.clock = [], [], {}, [], [], 0.0
        self.in_card = self.after = False

    # evalrun
    def unit_state(self):
        return "inactive" if self.in_card else self.unit

    def Card(self, stop_service, rec, max_s=None, heartbeat_s=None):
        world = self
        self.card_kw = {"max_s": max_s, "heartbeat_s": heartbeat_s}

        class _Card:
            lockfh = types.SimpleNamespace(fileno=lambda: 99)

            def __enter__(self):
                world.calls.append(("card-enter", stop_service)); world.in_card = True
                rec["window"] = {"lock": "taken", "stopped": True}
                return self

            def __exit__(self, *exc):
                world.calls.append(("card-exit",)); world.in_card = False; world.after = True
                rec["window"]["started"] = True
                return False
        return _Card()

    # card_window functions
    def http(self, url):
        if self.in_card:
            return None, "ConnectionRefusedError"
        if url.endswith("/v1/models"):
            return self.models, ""
        if not self.after:  # the preflight probe
            return 200, '{"status": "ok"}'
        ok = self.health_ok[0] if len(self.health_ok) == 1 else self.health_ok.pop(0)
        return (200, '{"status": "ok"}') if ok else (503, "loading")

    def systemctl(self, *args):
        self.calls.append(("systemctl", *args))
        ok = self.stop_ok if args[0] == "stop" else True
        return types.SimpleNamespace(returncode=0 if ok else 1, stdout="", stderr="" if ok else "denied")


@pytest.fixture
def world(monkeypatch):
    def make(old_export=False, real_procs=False, lock="/fake/gpu.lock", **kw):
        w = World(**kw)
        ev = types.ModuleType("evalrun"); ev.unit_state = w.unit_state; ev.Card = w.Card
        ev.__file__ = "/nonexistent-furnace-export/scripts/user/inference-eval.d/evalrun.py"
        ev.LOCK = lock; ev.lease_write = lambda *a: None; ev.beat = lambda: w.calls.append(("beat",))
        if old_export in ("all", "lease"):  # a furnace777 copy from before PR 200 lacks each of these
            del ev.lease_write
        if old_export in ("all", "beat"):
            del ev.beat
        if old_export in ("all", "card"):
            ev.Card = lambda stop_service, rec: w.Card(stop_service, rec)
        w.kids, w.fd_holders, w.killed = [], set(), []
        if not real_procs:
            monkeypatch.setattr(W, "descendants", lambda pid: list(w.kids))
            monkeypatch.setattr(W, "holds_fd", lambda pid, path: path == "/fake/gpu.lock" and pid in w.fd_holders)
            monkeypatch.setattr(W, "proc_stat", lambda pid: ("S", 1, pid, 1000 + pid) if pid in w.kids else None)

            def kill(pid, sig):
                w.killed.append((pid, sig)); w.kids.remove(pid) if pid in w.kids else None
            monkeypatch.setattr(W.os, "kill", kill)
            monkeypatch.setattr(W.os, "killpg", lambda pg, sig: w.killed.append(("pg", pg, sig)))
        monkeypatch.setitem(sys.modules, "evalrun", ev)
        monkeypatch.setattr(W, "http_code", w.http)
        monkeypatch.setattr(W, "user_systemctl", w.systemctl)
        monkeypatch.setattr(W, "timer_next_s", lambda: w.timer_next)
        monkeypatch.setattr(W.subprocess, "run", lambda *a, **k: pytest.fail("real subprocess call"))
        monkeypatch.setattr(W.urllib.request, "urlopen", lambda *a, **k: pytest.fail("real HTTP call"))

        def tick():
            w.clock += 10.0
            return w.clock
        monkeypatch.setattr(W, "time", types.SimpleNamespace(time=tick, sleep=w.sleeps.append))
        monkeypatch.setattr(W, "signal", types.SimpleNamespace(
            SIGALRM=14, SIGTERM=15, SIGINT=2, SIGHUP=1, SIGKILL=9, SIG_IGN="ign",
            signal=lambda s, h: w.signals.__setitem__(s, h), alarm=w.alarms.append))
        xpu = types.SimpleNamespace(mem_get_info=lambda: (8 * 2**30, 16 * 2**30), synchronize=lambda: None,
                                    empty_cache=lambda: w.calls.append(("empty_cache",)),
                                    set_per_process_memory_fraction=lambda f: w.calls.append(("fraction", round(f, 3))))
        monkeypatch.setattr(W, "torch", types.SimpleNamespace(xpu=xpu))
        monkeypatch.setattr(W.C, "ledger", lambda name, config, results, status="completed", **k: w.ledgers.append((status, results)))

        def exit3(code):
            w.calls.append(("os._exit", code)); raise Exit3(code)
        monkeypatch.setattr(W.os, "_exit", exit3)
        return w
    return make


def window(rehearse=False, deadline=10):
    return W.Window("t", {}, "/nonexistent-furnace-export", deadline, rehearse)


def events(w):
    return [e["event"] for e in w.ledgers[-1][1]["events"]]


def go(win, w, fail=None):
    def measure():
        w.calls.append(("measure", w.in_card))
        if fail:
            raise fail
        win.res["measurement"] = {"x": 1}
    return win.run(measure, release=lambda: w.calls.append(("release", w.in_card)), finish=lambda: w.calls.append(("finish",)))


def test_happy_path_order_and_restore(world):
    w = world(); win = window()
    go(win, w)
    assert events(w) == ["preflight", "bench-timer-not-paused", "card-window-entered", "measurement-done-releasing",
                         "card-window-exited", "restore-confirmed"]
    names = [c[0] for c in w.calls]
    assert names == ["card-enter", "measure", "release", "empty_cache", "card-exit", "finish"]
    assert ("measure", True) in w.calls and ("release", True) in w.calls  # both inside the card window
    assert w.ledgers[-1][0] == "completed" and w.ledgers[-1][1]["restore"]["confirmed"]
    assert w.alarms == [600, 0] and w.signals[14] is not None  # the deadline is armed and cleared
    assert all(w.signals[s] == "ign" for s in (15, 2, 1))  # TERM, INT, HUP ignored during the restore check
    assert 20 in w.sleeps  # the re-probe after the model load is the verdict


def test_unit_not_active_takes_nothing(world):
    w = world(unit="failed")
    with pytest.raises(SystemExit):
        go(window(), w)
    assert not any(c[0] in ("card-enter", "measure") for c in w.calls)


def test_timer_paused_and_resumed_when_it_could_fire(world):
    w = world(timer_next=60.0)
    go(window(), w)
    assert ("systemctl", "stop", W.TIMER) in w.calls and ("systemctl", "start", W.TIMER) in w.calls
    i, j = w.calls.index(("systemctl", "stop", W.TIMER)), w.calls.index(("systemctl", "start", W.TIMER))
    assert i < [c[0] for c in w.calls].index("card-enter") and j > [c[0] for c in w.calls].index("card-exit")
    assert "bench-timer-paused" in events(w) and "bench-timer-resumed" in events(w)


def test_timer_pause_failure_takes_nothing(world):
    w = world(timer_next=60.0, stop_ok=False)
    with pytest.raises(SystemExit):
        go(window(), w)
    assert not any(c[0] == "card-enter" for c in w.calls)


def test_timer_unreadable_takes_nothing(world):
    w = world(timer_next=None)
    with pytest.raises(SystemExit):
        go(window(), w)
    assert not any(c[0] == "card-enter" for c in w.calls)


def test_failed_measurement_still_releases_restores_and_records(world):
    w = world()
    with pytest.raises(ValueError):
        go(window(), w, fail=ValueError("boom"))
    names = [c[0] for c in w.calls]
    assert names == ["card-enter", "measure", "release", "empty_cache", "card-exit", "finish"]
    assert "window-ended-with-error" in events(w) and "restore-confirmed" in events(w)
    assert w.ledgers[-1][0] == "measurement-failed"


def test_restore_never_confirmed_exits_3_without_finish(world):
    w = world(health_ok=(False,))
    with pytest.raises(Exit3):
        go(window(), w)
    assert ("os._exit", 3) in w.calls and ("finish",) not in w.calls
    assert w.ledgers[-1][0] == "restore-not-confirmed" and not w.ledgers[-1][1]["restore"]["confirmed"]


def test_restore_lost_on_the_reprobe_exits_3(world):
    w = world(health_ok=(True, False))
    with pytest.raises(Exit3):
        go(window(), w)
    assert w.ledgers[-1][0] == "restore-not-confirmed"
    assert w.ledgers[-1][1]["restore"]["seconds_to_first_ok"] == 10.0  # it was ok once, then lost on the re-probe


def test_restore_needs_the_authenticated_endpoint(world):
    w = world(models=200)  # an open /v1/models is not the resident service as configured
    with pytest.raises(Exit3):
        go(window(), w)


def test_rehearsal_takes_no_card_and_caps_memory(world):
    w = world()
    go(window(rehearse=True), w)
    assert not any(c[0] == "card-enter" for c in w.calls)
    assert ("fraction", round((8 * 2**30 - int(0.75 * 2**30)) / (16 * 2**30), 3)) in w.calls
    assert events(w)[:3] == ["preflight", "rehearsal-no-window", "rehearsal-no-card"]


# ---- training windows: the card watchdog's entry conditions (FUR-WO-1134, PR 200) -----------------------------------
def training(max_s=3600, heartbeat_s=60):
    return W.Window("t", {}, "/nonexistent-furnace-export", 10, False, training=True, max_s=max_s, heartbeat_s=heartbeat_s)


@pytest.mark.parametrize("kw,what", [({"max_s": None}, "passes its own max_s"), ({"heartbeat_s": None}, "passes its own heartbeat_s"),
                                     ({"max_s": 0}, "max_s is seconds above 0"), ({"heartbeat_s": float("inf")}, "heartbeat_s is seconds above 0"),
                                     ({"max_s": 60, "heartbeat_s": 60}, "not below max_s")])
def test_training_window_needs_its_own_limits(world, kw, what):
    world()
    with pytest.raises(SystemExit, match=what):
        training(**kw)


@pytest.mark.parametrize("missing", ["all", "lease", "beat", "card"])
def test_training_window_refuses_an_export_from_before_pr_200(world, missing):
    w = world(old_export=missing)
    with pytest.raises(SystemExit, match="predates FUR-WO-1134"):
        training()
    W.Window("t", {}, "/nonexistent-furnace-export", 10, False)  # a non-training window still works with it
    assert not any(c[0] == "card-enter" for c in w.calls)


def test_training_window_passes_its_limits_and_beats(world):
    w = world(); win = training(max_s=7200, heartbeat_s=600)

    def measure():
        for _ in range(3):
            win.beat()
    win.run(measure, release=lambda: None)
    assert w.card_kw == {"max_s": 7200, "heartbeat_s": 600}
    assert w.calls.count(("beat",)) == 4  # one at the window's start, three from the loop
    assert w.ledgers[-1][1]["heartbeat"] == {"beats": 4, "late_gaps_s": [], "heartbeat_s": 600, "max_s": 7200}
    assert win.config["max_s"] == 7200 and win.config["training"] is True


def test_a_late_beat_is_recorded(world):
    w = world(); win = training(max_s=3600, heartbeat_s=5)  # the fake clock moves 10 s per reading
    win.run(lambda: win.beat(), release=lambda: None)
    assert "heartbeat-late" in events(w) and w.ledgers[-1][1]["heartbeat"]["late_gaps_s"]


def test_a_stray_child_is_refused_before_anything_is_taken(world):
    w = world(); w.kids = [4242]
    with pytest.raises(SystemExit, match="neither die with it nor hold"):
        training().run(lambda: None, release=lambda: None)
    assert not any(c[0] == "card-enter" for c in w.calls)


def test_a_child_holding_the_lock_fd_is_allowed(world):
    w = world(); w.kids = [4242]; w.fd_holders = {4242}
    training().run(lambda: None, release=lambda: None)
    assert w.ledgers[-1][0] == "completed"


def test_spawn_only_inside_the_card_and_with_its_safeguards(world, monkeypatch):
    w = world(); seen = {}

    class P:
        pid = 777

        def wait(self, timeout=None):
            w.kids.remove(777) if 777 in w.kids else None
            return 0

    def popen(args, **kw):
        seen.update(kw); w.kids.append(777)
        return P()
    monkeypatch.setattr(W.subprocess, "Popen", popen)
    win = training()
    with pytest.raises(RuntimeError, match="only inside"):
        win.spawn(["true"])  # no card yet: no lock fd to pass

    def measure():
        win.spawn(["true"]); win.beat()
        with pytest.raises(ValueError):
            win.spawn(["true"], pass_fds=())
    win.run(measure, release=lambda: w.calls.append(("release",)))
    assert seen["preexec_fn"] is W._pdeathsig and seen["pass_fds"] == (99,) and seen["start_new_session"] is True
    assert ("pg", 777, 15) in w.killed  # its process group is ended with the window
    names = [c[0] for c in w.calls]
    assert names.index("release") < names.index("card-exit") and "children-ended" in events(w)
    assert w.ledgers[-1][0] == "completed"


def test_spawn_refused_off_the_main_thread(world):
    import threading
    world(); win = training(); win.lockfd = 99; err = []
    t = threading.Thread(target=lambda: err.append(pytest.raises(RuntimeError, win.spawn, ["true"]))); t.start(); t.join()
    assert err and "main thread" in str(err[0].value)


def test_a_reused_pid_is_not_waved_through(world):
    w = world(); win = training(); win.spawned[4242] = 1  # spawned once, but the live 4242 started later (1000 + pid)
    w.kids = [4242]
    with pytest.raises(SystemExit, match="neither die"):
        win.check_children()


def test_a_child_appearing_mid_window_ends_it_and_the_restore_still_runs(world):
    w = world(); win = training()

    def measure():
        w.kids.append(4242); win.beat()
    with pytest.raises(SystemExit, match="neither die"):
        win.run(measure, release=lambda: w.calls.append(("release",)))
    assert (4242, 9) in w.killed  # ended by pid before the card was released
    assert ("release",) in w.calls and ("card-exit",) in w.calls
    assert "restore-confirmed" in events(w) and w.ledgers[-1][0] == "measurement-failed"


def test_rehearsal_beats_never_touch_the_shared_heartbeat(world):
    w = world(); win = W.Window("t", {}, "/nonexistent-furnace-export", 10, True, training=True, max_s=3600, heartbeat_s=60)
    win.run(lambda: win.beat(), release=lambda: None)
    assert ("beat",) not in w.calls and not any(c[0] == "card-enter" for c in w.calls)


def test_beat_belongs_to_training_windows(world):
    world()
    with pytest.raises(RuntimeError):
        window().beat()


def test_the_deadline_must_end_before_max_s(world):
    world()
    with pytest.raises(SystemExit, match="before the watchdog"):
        W.Window("t", {}, "/nonexistent-furnace-export", 60, False, training=True, max_s=3600, heartbeat_s=60)


def test_the_evalrun_must_come_from_the_given_copy(world):
    world()
    with pytest.raises(SystemExit, match="is not the one in"):
        W.Window("t", {}, "/another-export", 10, False, training=True, max_s=3600, heartbeat_s=60)


def test_a_late_tail_is_recorded(world):
    w = world(); win = training(max_s=3600, heartbeat_s=5)
    win.run(lambda: None, release=lambda: None)  # one beat at the start, none after: the clock moves 10 s per reading
    assert any(e["event"] == "heartbeat-late" and e.get("at") == "window end" for e in w.ledgers[-1][1]["events"])


# ---- the real helpers, no fakes (CPU, no card) --------------------------------------------------------------------
def test_pdeathsig_child_dies_with_its_parent(tmp_path):
    import os
    import signal
    import subprocess
    import time
    spike = Path(__file__).resolve().parents[1] / "experiments" / "rung1_5r_recursion" / "spike"
    code = (f"import sys, subprocess, time; sys.path.insert(0, {str(spike)!r}); from card_window import _pdeathsig; "
            "p = subprocess.Popen(['sleep', '120'], preexec_fn=_pdeathsig); print(p.pid, flush=True); time.sleep(120)")
    parent = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True)
    child = int(parent.stdout.readline())
    assert child in W.descendants(parent.pid)
    os.kill(parent.pid, signal.SIGKILL); parent.wait()

    def gone():
        try:
            with open(f"/proc/{child}/stat") as f:
                return f.read().rsplit(")", 1)[1].split()[0] == "Z"
        except FileNotFoundError:
            return True
    t0 = time.time()
    while not gone() and time.time() - t0 < 10:
        time.sleep(0.1)
    assert gone(), "the child outlived its parent"


def test_holds_fd_sees_an_open_file(tmp_path):
    import os
    f = tmp_path / "lock"; f.write_text("")
    assert not W.holds_fd(os.getpid(), str(f))
    with open(f):
        assert W.holds_fd(os.getpid(), str(f))


def test_descendants_sees_grandchildren_and_skips_zombies():
    import os
    import subprocess
    import time
    sh = subprocess.Popen(["sh", "-c", "sleep 30 & wait"])
    try:
        t0 = time.time()
        while len(W.descendants(os.getpid())) < 2 and time.time() - t0 < 5:
            time.sleep(0.05)
        d = W.descendants(os.getpid())
        assert sh.pid in d and len(d) >= 2  # the shell and its sleep
    finally:
        os.killpg(os.getpgid(sh.pid), 9) if os.getpgid(sh.pid) != os.getpgid(0) else (subprocess.run(["pkill", "-P", str(sh.pid)]), sh.kill())
        sh.wait()
    z = subprocess.Popen(["true"]); time.sleep(0.3)  # exited, not reaped: a zombie
    assert W.proc_stat(z.pid)[0] == "Z" and z.pid not in W.descendants(os.getpid())
    z.wait()


def test_a_real_spawned_group_inherits_the_lock_and_ends_with_the_window(world, tmp_path):
    import os
    import time
    lock = tmp_path / "gpu.lock"; lock.write_text("")
    w = world(real_procs=True, lock=str(lock)); win = training()
    with open(lock) as fh:
        win.lockfd = fh.fileno()
        p = win.spawn(["sh", "-c", "sleep 30 & wait"])
        t0 = time.time()
        while len(W.descendants(os.getpid())) < 2 and time.time() - t0 < 5:
            time.sleep(0.05)
        kids = W.descendants(os.getpid())
        assert len(kids) >= 2 and all(W.holds_fd(k, str(lock)) for k in kids)  # the grandchild inherited the fd
        win.check_children()  # passes: one spawned, the rest hold the lock
        win.end_children()
    assert W.descendants(os.getpid()) == [] and p.poll() is not None and "children-ended" in events(w)
