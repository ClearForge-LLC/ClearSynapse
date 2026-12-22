"""Stage 0's comparison rule (spike/r2_stage0.py: compare, threshold, verdict), CPU. Includes the three edge cases the
stage 0 adversarial pass left open: a true 0.0 hop maximum, a zero-norm reference, and a non-finite spread."""
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "rung1_5r_recursion" / "spike"))
from r2_stage0 import compare, threshold, verdict  # noqa: E402


def res(loss=1.0, g=(1.0, 2.0, 3.0), hops=None):
    return {"loss": torch.tensor([loss], dtype=torch.float64), "grads": {"w": torch.tensor(g, dtype=torch.float64)},
            "hops": {"h:a": 1.0, "h:b": 2.0} if hops is None else hops}


def test_identical_runs_agree_exactly():
    m = compare(res(), res())
    assert m["loss"]["rel_l2"] == 0 and m["grad:w"]["rel_l2"] == 0 and m["grad:w"]["cosine"] == 1.0
    assert m["loss"]["cosine"] is None  # a single number has no direction
    assert m["_hop_tags_match"]


def test_rel_l2_cosine_and_norm_ratio():
    m = compare(res(g=(2.0, 4.0, 6.0)), res())
    assert math.isclose(m["grad:w"]["rel_l2"], 1.0) and math.isclose(m["grad:w"]["cosine"], 1.0)
    assert math.isclose(m["grad:w"]["norm_ratio"], 2.0)


def test_true_zero_hop_maximum_is_not_nan():
    m = compare(res(hops={"h:a": 0.0, "h:b": 2.0}), res(hops={"h:a": 0.0, "h:b": 2.0}))
    assert m["hop_maxima"]["finite"] and m["hop_maxima"]["rel_l2"] == 0


def test_missing_hop_tag_fails():
    m = compare(res(hops={"h:a": 1.0}), res())
    assert not m["_hop_tags_match"]
    thr = threshold({"hop_maxima": {"rel_l2": 1e-6}})
    assert verdict(m, thr)["hop_maxima"] == "FAIL (hop tags differ)"


def test_zero_norm_reference():
    both = compare(res(g=(0.0, 0.0, 0.0)), res(g=(0.0, 0.0, 0.0)))["grad:w"]
    assert both["rel_l2"] == 0 and both["zero_reference"] and both["cosine"] is None
    one = compare(res(g=(1e-9, 0.0, 0.0)), res(g=(0.0, 0.0, 0.0)))["grad:w"]
    assert one["rel_l2"] == math.inf
    thr = threshold({"grad:w": {"rel_l2": 1e-6}})
    assert verdict({"grad:w": both}, thr)["grad:w"] == "trivial (both zero)"
    assert verdict({"grad:w": one}, thr)["grad:w"] == "FAIL"


def test_nonfinite_spread_gives_no_bar():
    t = threshold({"a": {"rel_l2": None}, "b": {"rel_l2": math.inf}, "n": {"rel_l2": math.nan}, "c": {"rel_l2": 1e-6}, "_x": True})
    for k in "abn":
        assert t[k]["informative"] is False and t[k]["rel_l2_max"] is None and t[k]["why"] == "spread not finite"
    assert t["c"] == {"rel_l2_max": 1e-4, "cosine_min": 0.9999, "informative": True}  # the 1e-4 floor
    assert "_x" not in t
    m = compare(res(), res())
    assert verdict({"grad:w": m["grad:w"]}, {"grad:w": t["a"]})["grad:w"] == "uninformative"


def test_nonfinite_and_tag_mismatch_fail_even_without_a_bar():
    unin = {"grad:w": {"rel_l2_max": None, "cosine_min": None, "informative": False},
            "hop_maxima": {"rel_l2_max": None, "cosine_min": None, "informative": False}}
    nan = compare(res(g=(1.0, float("inf"), 3.0)), res())
    assert verdict(nan, unin)["grad:w"] == "FAIL (non-finite)"
    tags = compare(res(hops={"h:a": 1.0, "h:c": 2.0}), res())
    assert verdict(tags, unin)["hop_maxima"] == "FAIL (hop tags differ)"


def test_threshold_scales_with_spread_and_caps_informative():
    t = threshold({"x": {"rel_l2": 1e-3}, "y": {"rel_l2": 0.02}})
    assert math.isclose(t["x"]["rel_l2_max"], 1e-2) and t["x"]["cosine_min"] == 0.999 and t["x"]["informative"]
    assert not t["y"]["informative"]  # 0.2 > 0.1


def test_verdicts():
    thr = threshold({"loss": {"rel_l2": 1e-6}, "grad:w": {"rel_l2": 1e-6}})
    ok = compare(res(loss=1.0 + 1e-5), res())
    assert verdict(ok, thr) == {"loss": "pass", "grad:w": "pass"}
    bad = compare(res(g=(1.0, 2.0, 3.1)), res())
    assert verdict(bad, thr)["grad:w"] == "FAIL"
    nan = compare(res(g=(1.0, float("nan"), 3.0)), res())
    assert nan["grad:w"]["finite"] is False and verdict(nan, thr)["grad:w"] == "FAIL (non-finite)"
    ref_nan = compare(res(), res(g=(1.0, float("inf"), 3.0)))
    assert verdict(ref_nan, thr)["grad:w"] == "uninformative (reference non-finite)"


def test_cosine_gate_applies():
    thr = {"grad:w": {"rel_l2_max": 10.0, "cosine_min": 0.999, "informative": True}}
    m = compare(res(g=(3.0, 2.0, 1.0)), res())  # rel_l2 under the loose bar, direction wrong
    assert verdict(m, thr)["grad:w"] == "FAIL"
