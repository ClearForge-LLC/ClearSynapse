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

    def Card(self, stop_service, rec):
        world = self

        class _Card:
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
    def make(**kw):
        w = World(**kw)
        ev = types.ModuleType("evalrun"); ev.unit_state = w.unit_state; ev.Card = w.Card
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
            SIGALRM=14, SIGTERM=15, SIGINT=2, SIGHUP=1, SIG_IGN="ign",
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
