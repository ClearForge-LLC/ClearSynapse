"""The check window driver (spike/s0_window.py), CPU only, no card: the pinned inputs and reference shards, "not run"
for any part that did not finish, the stop between steps, fresh links per (b) pass, and pass against pass. The hard
cap is s0_supervise (tests/test_s0_supervise.py); the whole pipeline runs on the CPU in the driver's dry phase."""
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
REF = [{"h": T(1.0, 2.0)}, {"h": T(3.0)}]  # the CPU reference of a two-step cell (one step, then the loss step)


def test_a_window_needs_its_okay(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["s0_window.py", "window", "--furnace", "/nonexistent"])
    with pytest.raises(SystemExit, match="okay"):
        SW.main()


def test_a_window_runs_only_under_the_supervisor(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["s0_window.py", "window", "--furnace", "/nonexistent", "--okay", "x"])
    for env in (None, "1"):  # unset, or set but not this process's parent
        if env is None:
            monkeypatch.delenv(SW.SUPERVISOR_ENV, raising=False)
        else:
            monkeypatch.setenv(SW.SUPERVISOR_ENV, env)
        with pytest.raises(SystemExit, match="s0_supervise"):
            SW.main()


@pytest.fixture
def out(tmp_path, monkeypatch):
    """A synthetic stage0/redesign directory: bars, record, reference shards and manifest, (b)'s reference, all pinned."""
    for mod in (SW, SW.A):
        monkeypatch.setattr(mod, "OUT", tmp_path); monkeypatch.setattr(mod, "CELLS", {"12x1": (12, 1)})
    monkeypatch.setattr(SW, "PARTS", [("c", "12x1"), ("b", "12x1")])
    bars = {"c": {"12x1": [{"i": 0, "role": "sender", "link": None, "bar": {"h": 1e-5}},
                           {"i": 1, "role": "loss", "link": None, "bar": {"h": 1e-5}}]},
            "b": {"0": {"loss": {"kind": "informative", "worst_jitter": 1e-4, "rel_l2_max": 1e-3}}}}
    (tmp_path / "bars.json").write_text(json.dumps(bars))
    (tmp_path / "steps-12x1.pt").write_bytes(b"record")
    ref = {"loss": T(2.0), "grads": {"w": T(1.0, 1.0)}, "hops": {"a": 1.0}}
    torch.save(ref, tmp_path / "e2e-12x1-eps0-ref.pt")
    monkeypatch.setattr(SW, "PINNED", {f: SW.sha_file(tmp_path / f) for f in ("bars.json", "steps-12x1.pt", "e2e-12x1-eps0-ref.pt")})
    d = SW.refs_dir("12x1"); d.mkdir()
    for k, o in enumerate(REF):
        torch.save(o, d / f"{k:04d}.pt")
    (d / "manifest.json").write_text(json.dumps({"record_sha256": SW.PINNED["steps-12x1.pt"],
                                                 "shards": {f"{k:04d}.pt": SW.sha_file(d / f"{k:04d}.pt") for k in range(len(REF))}}))
    monkeypatch.setattr(SW, "PINNED_REFS", {"12x1": SW.sha_file(d / "manifest.json")})
    return types.SimpleNamespace(dir=tmp_path, ref=ref, refs=d)


def c_rows(p1, p2):
    """A (c) part's saved rows, as c_part makes them from each step's two passes."""
    return [{"i": k, "pass1": {q: SW.metric(a[q], r[q]) for q in r}, "pass2": {q: SW.metric(b[q], r[q]) for q in r},
             "repeat": {q: SW.metric(b[q], a[q]) for q in r}} for k, (a, b, r) in enumerate(zip(p1, p2, REF))]


def save(d, name, finished, result):
    torch.save({"finished": finished, "result": result}, d / f"{name}.pt")


def test_a_changed_pinned_file_is_refused(out):
    SW.check_pins()
    (out.dir / "bars.json").write_text("{}")
    for f in (SW.check_pins, lambda: SW.judge(out.dir)):
        with pytest.raises(SystemExit, match="the power run used"):
            f()


def test_reference_shards_are_checked_against_their_manifest(out):
    SW.check_refs("12x1")
    SW.PINNED_REFS["12x1"] = "0" * 64
    with pytest.raises(SystemExit, match="not the pinned one"):
        SW.check_refs("12x1")
    SW.PINNED_REFS["12x1"] = SW.sha_file(out.refs / "manifest.json")
    torch.save({"h": T(9.0)}, out.refs / "0001.pt")
    with pytest.raises(SystemExit, match="differs from its manifest"):
        SW.check_refs("12x1")
    man = json.loads((out.refs / "manifest.json").read_text()); man["record_sha256"] = "0" * 64
    (out.refs / "manifest.json").write_text(json.dumps(man)); SW.PINNED_REFS["12x1"] = SW.sha_file(out.refs / "manifest.json")
    with pytest.raises(SystemExit, match="not made from the pinned record"):
        SW.check_refs("12x1")


def test_parts_that_did_not_finish_read_not_run(out):
    save(out.dir, "c-12x1", False, c_rows(REF[:1], REF[:1]))  # stopped after one step
    save(out.dir, "b-12x1", True, [out.ref, out.ref])
    r = SW.judge(out.dir)
    assert r["c-12x1-pass1"] == r["c-12x1-pass2"] == {"verdict": "not run", "saved_unfinished": True}
    assert "repeat-c-12x1" not in r and r["b-12x1-pass1"]["verdict"] == "pass"
    save(out.dir, "c-12x1", False, c_rows(REF, REF)); save(out.dir, "b-12x1", False, [out.ref, out.ref])  # saved unfinished
    r = SW.judge(out.dir)
    assert r["c-12x1-pass1"]["verdict"] == r["b-12x1-pass1"]["verdict"] == "not run"
    save(out.dir, "c-12x1", True, c_rows(REF[:1], REF[:1]))  # "finished" but short of its bars: never judged
    (out.dir / "b-12x1.pt").unlink()
    r = SW.judge(out.dir)
    assert r["c-12x1-pass1"]["verdict"] == "not run" and r["b-12x1-pass2"] == {"verdict": "not run", "saved_unfinished": False}


def test_failures_and_the_repeat(out):
    save(out.dir, "c-12x1", True, c_rows(REF, [{"h": T(1.0, 2.0 + 1e-3)}, {"h": T(3.0)}]))
    save(out.dir, "b-12x1", True, [{**out.ref, "loss": T(2.1)}, {**out.ref, "loss": T(math.inf)}])
    r = SW.judge(out.dir)
    assert r["c-12x1-pass1"]["verdict"] == "pass" and r["c-12x1-pass2"]["verdict"] == "FAIL"
    assert r["b-12x1-pass1"]["verdict"] == "FAIL" and r["b-12x1-pass2"]["verdict"] == "FAIL (non-finite)"
    assert math.isclose(r["repeat-c-12x1"]["h"]["max_rel"], 1e-3 / math.hypot(1.0, 2.0), rel_tol=1e-9)  # relative to pass 1


def test_a_part_with_no_informative_bar_is_uninformative_not_pass(out):
    bars = json.loads((out.dir / "bars.json").read_text())
    for row in bars["c"]["12x1"]:
        row["bar"]["h"] = None
    (out.dir / "bars.json").write_text(json.dumps(bars)); SW.PINNED["bars.json"] = SW.sha_file(out.dir / "bars.json")
    save(out.dir, "c-12x1", True, c_rows(REF, REF))
    assert SW.judge(out.dir)["c-12x1-pass1"]["verdict"] == "uninformative"


def test_steps_stop_between_steps_and_hand_each_output_over(monkeypatch):
    clock = [0.0]; monkeypatch.setattr(SW.time, "time", lambda: clock[0])
    monkeypatch.setattr(SW, "one_step", lambda model, L, st, pre: {"k": st["k"], "pre": pre})
    monkeypatch.setattr(SW, "loss_step", lambda model, lm, y: {"loss": True})
    sts = [{"k": k, "role": "sender", "out": [T(1.0), torch.full((1, 1), float(k))], "prefix_len": k} for k in range(3)]  # [.., seq, d]
    seen = []

    def each(k, f):
        seen.append((k, f())); clock[0] += 1
    assert SW.steps(None, None, (sts, None, None), stop_at=1.5, each=each) is False
    assert [k for k, _ in seen] == [0, 1]
    seen.clear(); clock[0] = 0
    assert SW.steps(None, None, (sts, None, None), stop_at=math.inf, each=each) is True
    assert [k for k, _ in seen] == [0, 1, 2, 3] and seen[-1][1] == {"loss": True}
    assert seen[0][1]["pre"] is None and seen[2][1]["pre"][0].tolist() == [[0.0], [1.0]]  # rebuilt from the recorded outputs


def test_each_b_pass_gets_fresh_links(out, monkeypatch):
    monkeypatch.setattr(SW, "PARTS", [("b", "12x1")]); seen = []
    L0 = torch.nn.Linear(1, 1)
    monkeypatch.setattr(SW, "run", lambda model, L, *a, **k: seen.append(L) or {"links": id(L)})
    log = {}
    SW.device_parts({"model": torch.nn.Linear(1, 1), "L": torch.nn.Linear(1, 1), "b": (None, None, None, None, None, L0)},
                    "cpu", math.inf, out.dir / "win", log)
    assert len(seen) == 2 and seen[0] is not seen[1] and all(s is not L0 for s in seen)
    assert torch.load(out.dir / "win" / "b-12x1.pt")["finished"] and log["b-12x1"]["finished"]


def test_a_part_after_the_drivers_stop_is_not_run(out):
    log = {}
    SW.device_parts({"model": torch.nn.Linear(1, 1), "L": torch.nn.Linear(1, 1)}, "cpu", -1.0, out.dir / "win", log)
    assert log["c-12x1"].startswith("not run") and not (out.dir / "win" / "c-12x1.pt").exists()


def test_repeat_summary_against_the_cpu_jitter():
    bars = [{"bar": {"h": 1e-5, "v": None}}, {"bar": {"h": 2e-5, "v": None}}]
    rows = [{"repeat": {"h": {"rel": 0.0, "finite": True}, "v": {"rel": 0.0, "finite": True}}},
            {"repeat": {"h": {"rel": 1e-6, "finite": True}, "v": {"rel": None, "finite": False}}}]
    s = SW.repeat_c(rows, bars)
    assert math.isclose(s["h"]["max_rel_over_cpu_jitter"], 1e-6 / (2e-5 / SW.A.BAR_MARGIN)) and s["h"]["max_rel"] == 1e-6
    assert s["v"] == {"max_rel": 0.0, "max_rel_over_cpu_jitter": 0.0, "nonfinite": 1}


def test_the_parts_and_the_stop():
    assert [SW.part_name(*p) for p in SW.PARTS] == ["c-12x1", "b-12x1", "c-40x3"]
    assert 0 < SW.DRIVER_STOP_S < SW.CAP_S


def test_the_drivers_stop_counts_from_the_card_not_from_prepare(monkeypatch):
    """prepare() (pins, about 18 GB of shards hashed, the model load) runs before the card and off the driver's clock:
    the stop is DRIVER_STOP_S after measure() starts, prepare_s is in the window's ledger, and the alarm comes after the
    own stop, inside the supervisor's cap."""
    clock = {"t": 1000.0}
    monkeypatch.setattr(SW.time, "time", lambda: clock["t"])

    def slow_prepare():
        clock["t"] += 250.0  # a slow prepare: under the old clock it would leave 50 s for the parts
        return {"manifests": {}, "model": torch.nn.Linear(1, 1), "L": torch.nn.Linear(1, 1)}
    seen = {}

    class FakeWindow:
        def __init__(self, name, config, furnace, deadline_min, rehearse):
            seen.update(config=config, deadline_s=deadline_min * 60); self.res = {}

        def run(self, measure, release):
            clock["t"] += 40.0  # preflight and the card's taking
            seen["card_at"] = clock["t"]; measure(); release()
    monkeypatch.setattr(SW, "prepare", slow_prepare)
    monkeypatch.setattr(SW, "device_parts", lambda prep, dev, stop_at, out, log: seen.update(stop_at=stop_at, dev=dev))
    monkeypatch.setitem(sys.modules, "card_window", types.SimpleNamespace(Window=FakeWindow))
    SW.phase_window(types.SimpleNamespace(furnace="/f", okay="ok"))
    assert seen["stop_at"] == seen["card_at"] + SW.DRIVER_STOP_S and seen["dev"] == "xpu"
    assert seen["config"]["prepare_s"] == 250.0 and seen["config"]["driver_stop_s"] == SW.DRIVER_STOP_S
    assert SW.DRIVER_STOP_S < seen["deadline_s"] == SW.DRIVER_STOP_S + SW.ALARM_MARGIN_S < SW.CAP_S
