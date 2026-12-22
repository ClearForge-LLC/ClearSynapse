"""Stage 0 redesign analysis rules (spike/s0_analysis.py), CPU, on synthetic runs. Pins the review's findings: no
crash judging (c), no vacuous (b) pass on all-zero tensors, an infinite or non-finite jitter quantity is "uninformative"
and never a bar, and a non-finite device fails."""
import math
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "rung1_5r_recursion" / "spike"))
import s0_analysis as A  # noqa: E402
from s0_redesign import MODULE_INJECT, injected, metric  # noqa: E402

T = lambda *v: torch.tensor(v, dtype=torch.float64)  # noqa: E731


def run(loss=1.0, g=(1.0, 2.0, 3.0), z=(0.0, 0.0), hops=(1.0, 2.0)):
    return {"loss": T(loss), "grads": {"w": T(*g), "unused": T(*z)}, "hops": {"h:a": hops[0], "h:b": hops[1]}}


def sp(*rels, finite=True):
    """A one-step pass: one step, one quantity per rel."""
    return [{"i": 0, "role": "sender", "link": "inner", "m": {f"q{k}": {"rel": r, "cos": None, "finite": finite} for k, r in enumerate(rels)}}]


def test_metric_flags_a_nonfinite_reference():
    assert metric(T(1.0, 2.0), T(1.0, math.nan)) == {"rel": None, "cos": None, "finite": True, "reference_finite": False}
    assert metric(T(math.inf, 2.0), T(1.0, 2.0))["finite"] is False
    assert metric(T(0.0, 0.0), T(0.0, 0.0))["rel"] == 0.0 and metric(T(1e-9, 0.0), T(0.0, 0.0))["rel"] == math.inf


def test_c_bars_and_judge():
    rows = A.c_bars([sp(1e-6, 1e-6), sp(2e-6, math.inf), sp(0.0, 1e-6)])
    assert math.isclose(rows[0]["bar"]["q0"], 2e-5) and rows[0]["bar"]["q1"] is None  # inf jitter: no bar
    assert A.c_bars([sp(0.0), sp(0.0)])[0]["bar"]["q0"] == A.FLOOR
    ok = A.c_judge(rows, sp(1.5e-5, 5.0))
    assert ok["pass"] and ok["judged"] == 1 and ok["uninformative"] == 1
    bad = A.c_judge(rows, sp(3e-5, 0.0))
    assert not bad["pass"] and bad["failing"] == 1 and math.isclose(bad["worst_ratio"], 1.5)
    assert not A.c_judge(rows, sp(None, None, finite=False))["pass"]
    nanref = [{"i": 0, "role": "s", "link": None, "m": {"q0": {"rel": None, "cos": None, "finite": True, "reference_finite": False}, "q1": {"rel": 0.0, "finite": True}}}]
    assert not A.c_judge(rows, nanref)["pass"]  # a non-finite reference at a judged quantity is no silent pass


def test_b_is_never_a_vacuous_pass():
    ref = run(); members = [run(loss=1.0 + d, g=(1.0, 2.0 + 10 * d, 3.0), hops=(1.0, 2.0 + 10 * d)) for d in (0.1, -0.2, 0.15)]
    bars = A.b_bars(ref, members)
    assert bars["grad:unused"]["kind"] == "trivial" and bars["grad:w"]["kind"] == "uninformative"
    assert all(b["kind"] != "informative" for b in bars.values())
    assert A.b_judge(bars, run(loss=99.0, g=(9.0, 9.0, 9.0)), ref)["verdict"] == "uninformative"


def test_b_bars_judge_and_nonfinite():
    ref = run(); members = [run(loss=1.0 + d, g=(1.0, 2.0 + d, 3.0), hops=(1.0, 2.0 + d)) for d in (1e-6, -2e-6, 1.5e-6)]
    bars = A.b_bars(ref, members)
    assert bars["loss"]["kind"] == "informative" and math.isclose(bars["loss"]["rel_l2_max"], 2e-5)
    assert A.b_judge(bars, run(loss=1.0 + 1e-5), ref)["verdict"] == "pass"
    assert A.b_judge(bars, run(loss=1.0 + 1e-3), ref)["verdict"] == "FAIL"
    assert A.b_judge(bars, run(g=(1.0, math.nan, 3.0)), ref)["verdict"] == "FAIL (non-finite)"
    nonfin = A.b_bars(ref, members + [run(g=(math.inf, 2.0, 3.0))])
    assert nonfin["grad:w"]["kind"] == "uninformative"


def test_a_envelope():
    ref = run(); members = [run(loss=1.0 + d, g=(1.0, 2.0 + d, 3.0), hops=(1.0, 2.0 + d)) for d in (0.1, -0.2, 0.3)]
    members.append(run(loss=math.nan))  # a non-finite member is left out of the envelope
    env = A.a_env(ref, members)
    assert math.isclose(env["loss"]["rel_l2_max"], 0.3)
    assert A.a_judge(env, run(loss=1.25, g=(1.0, 2.2, 3.0), hops=(1.0, 2.2)), ref)["verdict"] == "pass"
    assert A.a_judge(env, run(loss=1.5), ref)["verdict"] == "FAIL"
    assert A.a_judge(env, run(g=(3.0, 2.0, 1.0)), ref)["verdict"] == "FAIL"
    tilt = run(g=(1.2, 2.0, 2.8))  # rel_l2 0.076 inside the envelope's 0.080, cosine 0.9974 below its 0.9979
    assert A.compare(tilt, ref)["grad:w"]["rel_l2"] <= env["grad:w"]["rel_l2_max"]
    assert A.a_judge(env, tilt, ref) == {"verdict": "FAIL", "failing": ["grad:w"]}
    assert A.a_judge(env, run(loss=math.inf), ref)["verdict"] == "FAIL (non-finite)"


def _tiny():
    from transformers import GraniteConfig, GraniteForCausalLM
    torch.manual_seed(0)
    cfg = GraniteConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                        num_key_value_heads=2, max_position_embeddings=64)
    return GraniteForCausalLM(cfg).eval()


def test_module_injections_change_the_output_and_leave_no_trace():
    model = _tiny(); ids = torch.tensor([[1, 5, 9, 13, 2]])
    with torch.no_grad():
        ref = model(ids).logits.clone()
        for name in MODULE_INJECT:
            with injected(model, f"inject:{name}"):
                got = model(ids).logits
            if name == "modcopy":
                assert torch.equal(got, ref)  # the control: same patch path, bitwise equal
            else:
                assert not torch.equal(got, ref), name
            assert torch.equal(model(ids).logits, ref), f"{name} left a trace"
        with injected(model, "inject:rmsw1e-3"):
            norm = model.model.norm
            x = torch.randn(3, 32)
            assert torch.allclose(norm(x), type(norm).forward(norm, x) * (1 + 1e-3))
        with injected(model, "ref"), injected(model, "seed:3"), injected(model, "inject:scale1e-3"):
            assert torch.equal(model(ids).logits, ref)  # not a module injection: nothing patched


def test_an_injection_refuses_to_nest():
    model = _tiny()
    with injected(model, "inject:rmsw1e-3"):
        with pytest.raises(AssertionError, match="already patched"):
            with injected(model, "inject:modcopy"):
                pass
