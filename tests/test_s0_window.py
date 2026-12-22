"""The check window driver (spike/s0_window.py), CPU only, no card: the pinned inputs, "not run" for any part that did
not finish, the stop between steps, and pass against pass. The hard cap is s0_supervise (tests/test_s0_supervise.py);
the whole pipeline runs on the CPU in the driver's dry phase."""
import json
import math
import sys
import types
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "rung1_5r_recursion" / "spike"))
import s0_window as SW  # noqa: E402

T = lambda *v: torch.tensor(v, dtype=torch.float64)  # noqa: E731


def test_a_window_needs_its_okay(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["s0_window.py", "window", "--furnace", "/nonexistent"])
    with pytest.raises(SystemExit, match="okay"):
        SW.main()


@pytest.fixture
def out(tmp_path, monkeypatch):
    """A synthetic stage0/redesign directory: bars, records, CPU references, the (b) reference, all pinned."""
    monkeypatch.setattr(SW, "OUT", tmp_path); monkeypatch.setattr(SW.A, "OUT", tmp_path)
    monkeypatch.setattr(SW, "CELLS", {"12x1": (12, 1)}); monkeypatch.setattr(SW.A, "CELLS", {"12x1": (12, 1)})
    monkeypatch.setattr(SW, "PIECES", [("c", "12x1", 1), ("c", "12x1", 2), ("b", "12x1", 1), ("b", "12x1", 2)])
    bars = {"c": {"12x1": [{"i": 0, "role": "sender", "link": None, "bar": {"h": 1e-5}},
                           {"i": 1, "role": "loss", "link": None, "bar": {"h": 1e-5}}]},
            "b": {"0": {"loss": {"kind": "informative", "worst_jitter": 1e-4, "rel_l2_max": 1e-3}}}}
    (tmp_path / "bars.json").write_text(json.dumps(bars))
    (tmp_path / "steps-12x1.pt").write_bytes(b"record")
    torch.save({"record_sha256": "x", "outs": [{"h": T(1.0, 2.0)}, {"h": T(3.0)}]}, tmp_path / "window-refs-12x1.pt")
    ref = {"loss": T(2.0), "grads": {"w": T(1.0, 1.0)}, "hops": {"a": 1.0}}
    torch.save(ref, tmp_path / "e2e-12x1-eps0-ref.pt")
    pins = {f: SW.sha_file(tmp_path / f) for f in ("bars.json", "steps-12x1.pt", "e2e-12x1-eps0-ref.pt")}
    monkeypatch.setattr(SW, "PINNED", pins)
    t = torch.load(tmp_path / "window-refs-12x1.pt"); t["record_sha256"] = pins["steps-12x1.pt"]; torch.save(t, tmp_path / "window-refs-12x1.pt")
    return types.SimpleNamespace(dir=tmp_path, ref=ref)


def save(d, name, finished, result):
    torch.save({"finished": finished, "result": result}, d / f"{name}.pt")


def test_a_changed_pinned_file_is_refused(out):
    SW.check_pins()
    (out.dir / "bars.json").write_text("{}")
    with pytest.raises(SystemExit, match="the power run used"):
        SW.check_pins()
    with pytest.raises(SystemExit, match="the power run used"):
        SW.judge(out.dir)


def test_parts_that_did_not_finish_read_not_run(out):
    save(out.dir, "c-12x1-pass1", True, [{"h": T(1.0, 2.0)}, {"h": T(3.0)}])
    save(out.dir, "c-12x1-pass2", False, [{"h": T(1.0, 2.0)}])  # stopped at the cap after one step
    save(out.dir, "b-12x1-pass1", True, out.ref)
    r = SW.judge(out.dir)
    assert r["c-12x1-pass1"]["verdict"] == "pass"
    assert r["c-12x1-pass2"] == {"verdict": "not run", "saved_unfinished": True}
    assert r["b-12x1-pass1"]["verdict"] == "pass"
    assert r["b-12x1-pass2"] == {"verdict": "not run", "saved_unfinished": False}
    assert "repeat-c-12x1" not in r and "repeat-b-12x1" not in r  # a repeat needs both passes


def test_failures_and_the_repeat(out):
    save(out.dir, "c-12x1-pass1", True, [{"h": T(1.0, 2.0)}, {"h": T(3.0)}])
    save(out.dir, "c-12x1-pass2", True, [{"h": T(1.0, 2.0 + 1e-3)}, {"h": T(3.0)}])
    save(out.dir, "b-12x1-pass1", True, {**out.ref, "loss": T(2.1)})
    save(out.dir, "b-12x1-pass2", True, {**out.ref, "loss": T(math.inf)})
    r = SW.judge(out.dir)
    assert r["c-12x1-pass1"]["verdict"] == "pass" and r["c-12x1-pass2"]["verdict"] == "FAIL"
    assert r["b-12x1-pass1"]["verdict"] == "FAIL" and r["b-12x1-pass2"]["verdict"] == "FAIL (non-finite)"
    assert math.isclose(r["repeat-c-12x1"]["h"]["max_rel"], 1e-3 / math.hypot(1.0, 2.001), rel_tol=1e-9)  # relative to pass 2
    assert r["repeat-b-12x1"]["loss"] is None or not math.isfinite(r["repeat-b-12x1"]["loss"])


def test_the_driver_stops_between_steps(out):
    steps = ([], {"hs": None}, None)
    assert SW.step_outputs(None, None, steps, stop_at=0.0) == ([], False)


def test_repeat_summary_against_the_cpu_jitter():
    bars = [{"bar": {"h": 1e-5, "v": None}}, {"bar": {"h": 2e-5, "v": None}}]
    p1 = [{"h": T(1.0, 2.0), "v": T(1.0)}, {"h": T(3.0, 4.0), "v": T(2.0)}]
    p2 = [{"h": T(1.0, 2.0), "v": T(1.0)}, {"h": T(3.0, 4.0 + 5e-6), "v": T(math.nan)}]
    s = SW.repeat_c(p1, p2, bars)
    assert math.isclose(s["h"]["max_rel"], 1e-6, rel_tol=1e-3)
    assert math.isclose(s["h"]["max_rel_over_cpu_jitter"], 1e-6 / (2e-5 / SW.A.BAR_MARGIN), rel_tol=1e-3)
    assert s["v"] == {"max_rel": 0.0, "max_rel_over_cpu_jitter": 0.0, "nonfinite": 1}


def test_each_part_runs_twice_back_to_back():
    assert [SW.piece_name(*p) for p in SW.PIECES] == ["c-12x1-pass1", "c-12x1-pass2", "b-12x1-pass1", "b-12x1-pass2",
                                                      "c-40x3-pass1", "c-40x3-pass2"]
    assert SW.CAP_S == 600 and 0 < SW.CAP_S - SW.STOP_MARGIN_S < SW.CAP_S
