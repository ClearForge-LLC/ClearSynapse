"""The window's hard cap outside the driver (spike/s0_supervise.py), on the CPU with fakes for the unit, the service
probes and the bench timer; the driver, the GPU lock and the process group are real. No card is touched."""
import subprocess
import sys
import time
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "rung1_5r_recursion" / "spike"))
import s0_supervise as SV  # noqa: E402

PY = sys.executable


def hung_driver(lock):
    """A driver that takes the GPU lock, ignores TERM, and hangs (as on a hung kernel)."""
    return [PY, "-c", f"import fcntl, signal, time; f = open({str(lock)!r}, 'a'); fcntl.flock(f, fcntl.LOCK_EX); "
                      "signal.signal(signal.SIGTERM, signal.SIG_IGN); print('holding', flush=True); time.sleep(1000)"]


@pytest.fixture
def box(tmp_path, monkeypatch):
    b = types.SimpleNamespace(unit="inactive", timer="inactive", calls=[], ledgers=[], tmp=tmp_path, window_pauses_timer=False)
    systemctl = tmp_path / "systemctl"
    systemctl.write_text(f"#!/bin/sh\necho \"$@\" >> {tmp_path / 'systemctl.log'}\necho active > {tmp_path / 'unit'}\n")
    systemctl.chmod(0o755)
    (tmp_path / "unit").write_text("inactive\n")
    b.E = types.SimpleNamespace(LOCK=str(tmp_path / "gpu.lock"), STAMP=str(tmp_path / "stamp"), UNIT="fake.service",
                                SYSTEMCTL=str(systemctl), ACTIVATING_S=5,
                                unit_state=lambda: (tmp_path / "unit").read_text().strip())

    def user_systemctl(*args):
        b.calls.append(args); out = b.timer
        if args[0] == "start":
            b.timer = "active"
        if args[0] == "is-active" and len(b.calls) == 1 and b.window_pauses_timer:
            b.timer = "inactive"  # the window pauses the bench timer after the supervisor read it
        return types.SimpleNamespace(returncode=0, stdout=out if args[0] == "is-active" else "", stderr="")
    monkeypatch.setattr(SV.CW, "user_systemctl", user_systemctl)
    monkeypatch.setattr(SV.CW, "service_probe", lambda E: (E.unit_state(), (200, '{"status": "ok"}'), 401, E.unit_state() == "active"))
    monkeypatch.setattr(SV.C, "ledger", lambda name, config, results, status: b.ledgers.append((status, results)))
    return b


def events(b):
    return [e["event"] for e in b.ledgers[-1][1]["events"]]


def test_a_hung_driver_that_ignores_term_is_killed_and_the_unit_restored(box):
    lock = box.E.LOCK; open(lock, "a").close()
    box.timer, box.window_pauses_timer = "active", True
    t0 = time.time()
    rc = SV.supervise(hung_driver(lock), box.E, cap_s=2, grace_s=1, lock_wait_s=5, health_wait_s=5, settle_s=0)
    assert rc == 0 and time.time() - t0 < 10
    ev = events(box)
    assert ev[:3] == ["driver-started", "cap-reached", "driver-ended"]
    assert box.ledgers[-1][1]["events"][2]["by"] == "KILL"  # TERM was ignored
    assert ev.index("lock-taken") < ev.index("unit-started") < ev.index("restore-confirmed")
    assert "bench-timer-resumed" in ev and ("start", SV.CW.TIMER) in box.calls
    assert (box.tmp / "systemctl.log").read_text().split() == ["start", "fake.service"] and (box.tmp / "stamp").exists()
    assert box.ledgers[-1][0] == "capped-restored"


def test_a_driver_that_finishes_is_not_touched_and_the_service_confirmed(box):
    (box.tmp / "unit").write_text("active\n")
    rc = SV.supervise([PY, "-c", "pass"], box.E, cap_s=30, health_wait_s=5, settle_s=0)
    assert rc == 0 and box.ledgers[-1][0] == "completed"
    assert "cap-reached" not in events(box) and "lock-taken" not in events(box) and not (box.tmp / "systemctl.log").exists()


def test_a_capped_driver_with_the_unit_still_active_starts_nothing_and_leaves_the_timer(box):
    (box.tmp / "unit").write_text("active\n")  # timer inactive before: the operator's choice, left alone
    rc = SV.supervise(hung_driver(box.E.LOCK), box.E, cap_s=1, grace_s=1, lock_wait_s=5, health_wait_s=5, settle_s=0)
    assert rc == 0 and "unit-already-active" in events(box) and not (box.tmp / "systemctl.log").exists()
    assert not any(c[0] == "start" for c in box.calls) and box.ledgers[-1][0] == "capped-restored"


def test_the_lock_is_waited_for_and_a_failed_unit_is_not_started(box):
    holder = subprocess.Popen([PY, "-c", f"import fcntl, time; f = open({box.E.LOCK!r}, 'a'); fcntl.flock(f, fcntl.LOCK_EX); "
                                         "print('holding', flush=True); time.sleep(1.5)"], stdout=subprocess.PIPE)
    assert holder.stdout.readline().strip() == b"holding"
    (box.tmp / "unit").write_text("failed\n")
    rc = SV.supervise([PY, "-c", "pass"], box.E, cap_s=30, lock_wait_s=10, health_wait_s=1, settle_s=0)
    holder.wait()
    lt = [e for e in box.ledgers[-1][1]["events"] if e["event"] == "lock-taken"]
    assert rc == 3 and lt and lt[0]["waited_s"] >= 1 and "UNIT-FAILED-NOT-STARTED" in events(box)
    assert box.ledgers[-1][0] == "restore-refused-unit-failed" and not (box.tmp / "systemctl.log").exists()


def test_a_driver_that_cannot_be_ended_gets_nothing_started(box, monkeypatch):
    monkeypatch.setattr(SV, "group_alive", lambda pgid: True)  # as a process stuck in the kernel on a hung card
    rc = SV.supervise([PY, "-c", "pass"], box.E, cap_s=30, gone_wait_s=1, health_wait_s=1, settle_s=0)
    assert rc == 3 and box.ledgers[-1][0] == "driver-unkillable" and "lock-taken" not in events(box)
    assert not (box.tmp / "systemctl.log").exists()


def test_a_driver_that_failed_is_not_completed(box):
    (box.tmp / "unit").write_text("active\n")
    rc = SV.supervise([PY, "-c", "raise SystemExit(2)"], box.E, cap_s=30, health_wait_s=1, settle_s=0)
    assert rc == 0 and box.ledgers[-1][0] == "driver-exit-2"


def test_a_driver_that_died_gets_the_unit_started_and_the_timer_resumed_and_knows_its_supervisor(box):
    box.timer, box.window_pauses_timer = "active", True  # the window paused the timer, then its process died
    envf = box.tmp / "env"
    drv = [PY, "-c", f"import os; open({str(envf)!r}, 'w').write(os.environ.get({SV.SUPERVISOR_ENV!r}, ''))"]
    rc = SV.supervise(drv, box.E, cap_s=30, lock_wait_s=5, health_wait_s=5, settle_s=0)
    assert rc == 0 and "unit-started" in events(box) and box.ledgers[-1][0] == "completed"
    assert "bench-timer-resumed" in events(box) and envf.read_text() == str(SV.os.getpid())


def test_no_start_while_another_process_holds_the_lock(box):
    holder = subprocess.Popen(hung_driver(box.E.LOCK), stdout=subprocess.PIPE)
    try:
        assert holder.stdout.readline().strip() == b"holding"
        rc = SV.supervise([PY, "-c", "pass"], box.E, cap_s=30, lock_wait_s=1, health_wait_s=1, settle_s=0)
    finally:
        holder.kill(); holder.wait()
    assert rc == 3 and box.ledgers[-1][0] == "restore-blocked-lock-held"
    assert "LOCK-STILL-HELD" in events(box) and not (box.tmp / "systemctl.log").exists()


def test_a_grandchild_in_the_drivers_group_is_ended_too(box):
    (box.tmp / "unit").write_text("active\n")
    pidf = box.tmp / "gc.pid"
    drv = [PY, "-c", f"import subprocess; p = subprocess.Popen(['sleep', '300']); open({str(pidf)!r}, 'w').write(str(p.pid))"]
    SV.supervise(drv, box.E, cap_s=30, health_wait_s=1, settle_s=0)
    gc = int(pidf.read_text()); time.sleep(0.2)
    st = Path(f"/proc/{gc}/stat")
    assert not st.exists() or st.read_text().rsplit(")", 1)[1].split()[0] == "Z"


def test_a_zombie_is_not_counted_as_alive():
    live = subprocess.Popen(["sleep", "30"], start_new_session=True)
    dead = subprocess.Popen([PY, "-c", "pass"], start_new_session=True)
    try:
        t0 = time.time()
        while Path(f"/proc/{dead.pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z" and time.time() - t0 < 10:
            time.sleep(0.05)
        assert SV.group_alive(live.pid) and not SV.group_alive(dead.pid)  # dead is a zombie until waited for
    finally:
        live.kill(); live.wait(); dead.wait()
