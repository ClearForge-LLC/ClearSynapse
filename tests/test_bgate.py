"""Option B's rules and helpers (architect rulings on the B plan at 23eb8a9), on synthetic inputs and the tiny Granite."""
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "rung1_5r_recursion" / "spike"))
import bgate as B  # noqa: E402
from test_f21 import tiny  # noqa: E402

P = B.POSITIVE


def s(correct, false_hits=0, finite=True):
    return {"correct": correct, "false_hits": false_hits, "finite": finite}


def good():
    dec = {"full": {g: s(23) for g in B.GATES}, "masked": {g: s(0) for g in B.GATES}}
    dec["masked"][1e-2] = s(4)
    wrong = {1e-2: s(1)}
    growth = {(c, r): {g: {"total_growth": 0.5, "finite": True} for g in B.GATES} for c in ("12x1", "40x3") for r in ("full", "masked")}
    return dec, wrong, growth


def verdict(dec, wrong, growth):
    rules, passing, v = B.b_rules(dec, wrong, growth)
    return v, sorted(k for k, x in rules.items() if x["stop"]), passing


def test_continue_only_when_every_rule_passes_and_one_g_passes_all_three():
    assert verdict(*good()) == ("continue", [], [1e-2])


def test_b1_harm_free_needs_22_of_32_at_some_g_above_0():
    dec, wrong, growth = good()
    for g in P:
        dec["full"][g] = s(21)
    assert verdict(dec, wrong, growth)[1] == ["B1_harm", "B2_transmission"]
    dec["full"][1e-2] = s(22)
    assert verdict(dec, wrong, growth) == ("continue", [], [1e-2])
    dec["full"].pop(1e-1)
    assert "B1_harm" in verdict(dec, wrong, growth)[1]  # a gate not measured: not evaluable


def test_b2_needs_2_true_hits_no_false_hits_and_a_margin_of_2_over_the_wrong_question():
    dec, wrong, growth = good(); dec["masked"][1e-2] = s(1)
    assert verdict(dec, wrong, growth)[1] == ["B2_transmission"]
    dec["masked"][1e-2] = s(4, false_hits=1)
    assert verdict(dec, wrong, growth)[1] == ["B2_transmission"]
    dec["masked"][1e-2] = s(4); wrong[1e-2] = s(3)
    assert verdict(dec, wrong, growth)[1] == ["B2_transmission"]  # 4 - 3 < 2: could be guessing
    wrong[1e-2] = s(2)
    assert verdict(dec, wrong, growth)[0] == "continue"  # 4 - 2 = 2
    dec, wrong, growth = good(); wrong.clear()
    assert verdict(dec, wrong, growth)[1] == ["B2_transmission"]  # the control not run where the masked receiver scored


def test_b2_counts_only_harm_free_gates():
    dec, wrong, growth = good(); dec["full"][1e-2] = s(10)
    v, stops, _ = verdict(dec, wrong, growth)
    assert stops == ["B2_transmission"]


def test_b3_needs_total_growth_at_most_1_in_both_cells_and_receivers_at_some_g():
    dec, wrong, growth = good()
    for c in growth:
        for g in P:
            growth[c][g]["total_growth"] = 1.5
    assert verdict(dec, wrong, growth)[1] == ["B3_growth"]
    growth[("40x3", "masked")][1e-2]["total_growth"] = 1.0
    for c in growth:
        growth[c][1e-2]["total_growth"] = 1.0
    assert verdict(dec, wrong, growth) == ("continue", [], [1e-2])
    growth.pop(("40x3", "full"))
    assert "B3_growth" in verdict(dec, wrong, growth)[1]  # a cell and receiver not measured


def test_b4_any_non_finite():
    dec, wrong, growth = good(); dec["full"][0.0] = s(23, finite=False)
    assert verdict(dec, wrong, growth)[1] == ["B4_non_finite"]
    dec, wrong, growth = good(); growth[("12x1", "full")][1e-3]["finite"] = False
    assert verdict(dec, wrong, growth)[1] == ["B4_non_finite"]


def test_the_wrong_partner_is_the_next_item_with_a_different_gold():
    items = [{"gold": g} for g in ("5", "5", "7", "5")]
    assert B.wrong_partner(items) == [2, 2, 3, 2]


def test_a_false_hit_is_the_gold_anywhere_in_the_decoded_prompt():
    class Tok:
        def decode(self, ids):
            return "Today's Date: December 21, 2026. Leo has some shells."
    assert B.false_hit(Tok(), torch.tensor([[1]]), "21") and B.false_hit(Tok(), torch.tensor([[1]]), "2026")
    assert not B.false_hit(Tok(), torch.tensor([[1]]), "13")


def test_growth_rows_total_is_last_over_first():
    rel = [1e-4, 2e-4, 4e-4, 9.0, 1e-4, 1e-4, 3e-4]  # m = 3: sender 0..2, hand-off 3, receiver 4..6
    g = B.growth_rows(rel, 3)
    assert math.isclose(g["growth_per_step_sender_round1"], 2.0) and math.isclose(g["total_growth"], 3.0)
    assert math.isclose(g["growth_per_step_receiver_round1"], math.sqrt(3.0)) and g["finite"]


def test_plain_gap_0_is_the_plain_decode():
    from common import greedy
    model = tiny(); ids = torch.tensor([[1, 5, 9, 13]])

    class Tok:
        eos_token_id = None
    ref, _ = greedy(model, model.get_input_embeddings()(ids), 8, None)
    assert B.plain_gap(model, Tok(), ids, 0, 8) == ref
