"""F-21 measurement plumbing (spike/f21.py), CPU, on a tiny Granite: the split jitter equals s0_redesign.jitter, the
inner-link overrides nest and restore, the fp64 cast lift is complete and restored, and the agreement summary."""
import copy
import math
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "rung1_5r_recursion" / "spike"))
import f21  # noqa: E402
from rounds import Links, episode  # noqa: E402
from s0_redesign import jitter  # noqa: E402


def tiny(dtype=torch.float32):
    from transformers import GraniteConfig, GraniteForCausalLM
    torch.manual_seed(0)
    cfg = GraniteConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                        num_key_value_heads=2, max_position_embeddings=128)
    m = GraniteForCausalLM(cfg).to(dtype).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    m.set_attn_implementation("eager_decomposed")
    return m


def links(eps=1e-2):
    torch.manual_seed(0); L = Links(32, 0.5)
    with torch.no_grad():
        for p in L.parameters():
            p.add_(eps * torch.randn(p.shape, generator=torch.Generator().manual_seed(1)))
    return L


def test_split_jitter_equals_jitter():
    m1, l1, m2, l2 = tiny(), links(), tiny(), links()
    jitter(m1, l1, 5, 1e-3)
    st = f21.jitter_model(m2, 5, 1e-3); f21.jitter_links(l2, st, 1e-3)
    assert all(torch.equal(a, b) for a, b in zip(m1.state_dict().values(), m2.state_dict().values()))
    assert all(torch.equal(a, b) for a, b in zip(l1.state_dict().values(), l2.state_dict().values()))


def ep(model, L, cap=None):
    full, masked = torch.tensor([[1, 5, 9, 13]]), torch.tensor([[1, 5, 2, 13]])
    return episode(model, L, full, masked, 3, 2, mode="ckpt", cap=cap, y_ids=torch.tensor([[7, 8]]), block=16)


def test_overrides_nest_and_restore():
    model, L = tiny(), links(); h = torch.randn(1, 1, 32)
    base = L.inner(h)
    with f21.nonexpanding(L, 2.0):
        assert torch.allclose(L.inner(h), base / 2)
        with f21.perturbed_first_inner(L, 1e-3):
            first, second = L.inner(h), L.inner(h)
            assert not torch.allclose(first, base / 2) and torch.allclose(second, base / 2)
        assert torch.allclose(L.inner(h), base / 2)  # the outer override is back
    assert "inner" not in L.__dict__ and torch.equal(L.inner(h), base)


def test_zero_delta_is_the_clean_run_and_a_delta_moves_every_later_hop():
    model, L = tiny(), links()
    taps = {}
    for d in (0.0, 0.0, 1e-4):
        t = f21.Tap()
        with torch.no_grad(), f21.perturbed_first_inner(L, d):
            ep(model, L, t)
        taps.setdefault(d, []).append(t.h)
    assert all(torch.equal(a, b) for a, b in zip(*taps[0.0]))
    assert all(not torch.equal(a, b) for a, b in zip(taps[1e-4][0], taps[0.0][0]))


def test_fp64_casts_are_lifted_and_restored():
    from transformers.models.granite import modeling_granite as MG
    f0, n0 = torch.Tensor.float, MG.GraniteRMSNorm.forward
    model = tiny(torch.float64); L = links().double()
    seen = []
    with f21.fp64_casts():
        assert torch.ones(2, dtype=torch.float64).float().dtype == torch.float64
        assert torch.ones(2, dtype=torch.float16).float().dtype == torch.float32
        h = model.model.norm.register_forward_hook(lambda m, i, o: seen.append(o.dtype))
        t = f21.Tap(); ep(model, L, t)["loss"].backward(); h.remove()
        x = torch.randn(4, 32, dtype=torch.float64) * 1e3  # an fp32 rsqrt would show at 1e-8
        n = model.model.norm
        ref = n.weight * x / torch.sqrt((x * x).mean(-1, keepdim=True) + n.variance_epsilon)
        assert torch.allclose(n(x), ref, rtol=1e-13, atol=0)
    assert set(seen) == {torch.float64} and all(p.grad.dtype == torch.float64 for p in L.parameters() if p.grad is not None)
    assert torch.Tensor.float is f0 and MG.GraniteRMSNorm.forward is n0


def test_spectral_rel_is_one_at_identity_and_matches_the_exact_jacobian():
    h = torch.randn(32) * 5
    assert math.isclose(f21.spectral_rel(links(0.0), h), 1.0, rel_tol=1e-5)
    L = links(0.3)
    J = torch.autograd.functional.jacobian(lambda x: L.inner(x) / L.scale, h)
    assert math.isclose(f21.spectral_rel(L, h, iters=200), float(torch.linalg.matrix_norm(J, 2)), rel_tol=1e-4)


def test_agreement():
    a = torch.tensor([1.0, 0.0], dtype=torch.float64)
    r = f21.agreement([a, a * 2, -a])
    assert r["pairs"] == 3 and r["cos_min"] == -1 and r["negative_pairs"] == 2 and r["abs_cos_min"] == 1 and r["norm_max_over_min"] == 2
    assert f21.agreement([a * 0, a]) is None
    assert f21.agreement([a, a * math.inf]) == {"finite": False}


def test_distance_per_link():
    L0, L = links(0.0), links(0.0)
    with torch.no_grad():
        L.r_in.w2.weight[0, 0] = 3.0; L.r_out_sr.w3.weight[1, 1] += 4.0
    d = f21.distance(L, L0)
    assert d["r_in"]["frobenius"] == 3.0 and d["r_out_sr"]["frobenius"] == 4.0 and d["r_out_rs"]["frobenius"] == 0.0


def test_the_radius_is_the_first_point_below_the_bar():
    ag = lambda c: {"cos_median": c}  # noqa: E731
    assert f21.radius_of([(0, ag(1.0)), (1, None), (2, ag(0.95)), (3, ag(0.5)), (4, ag(0.99))]) == {"radius_between": [2, 3], "first_below": 3}
    assert f21.radius_of([(0, ag(0.2))]) == {"radius_between": [None, 0], "first_below": 0}
    assert f21.radius_of([(0, ag(0.99)), (1, {"finite": False})]) == {"radius_between": [0, 1], "first_below": 1}
    assert f21.radius_of([(0, ag(0.99)), (1, ag(0.9))]) == {"radius_above": 1}


# ---- option A (architect ruling): jitter-seeded start, decode, growth on a saved state, the stop rules ----------------
def test_tag_is_unchanged_without_a_jitter_seed():
    from argparse import Namespace
    a = Namespace(cell="12x1", opt="adamw", lr=5e-4, steps=20)
    assert f21.tag_of(a) == "12x1-adamw-0.0005-n20" == f21.tag_of(Namespace(**vars(a), jitter_seed=None))
    assert f21.tag_of(Namespace(**vars(a), jitter_seed=2)) == "12x1-adamw-0.0005-n20-j2"


def test_a_seeded_start_is_the_lines_jitter_and_an_unseeded_one_is_untouched(monkeypatch):
    monkeypatch.setattr(f21, "_links", lambda model, eps, d=None: links(0.0))
    m0, m1, m2 = tiny(), tiny(), tiny()
    L = f21.start_links(m1, None)
    assert all(torch.equal(a, b) for a, b in zip(m0.state_dict().values(), m1.state_dict().values()))
    assert all(torch.equal(a, b) for a, b in zip(links(0.0).state_dict().values(), L.state_dict().values()))
    Lj, Lref = f21.start_links(m2, 5), links(0.0)
    jitter(m1, Lref, 5)
    assert all(torch.equal(a, b) for a, b in zip(m1.state_dict().values(), m2.state_dict().values()))
    assert all(torch.equal(a, b) for a, b in zip(Lref.state_dict().values(), Lj.state_dict().values()))
    assert not torch.equal(m2.state_dict()["model.layers.0.mlp.down_proj.weight"], m0.state_dict()["model.layers.0.mlp.down_proj.weight"])


def test_decode_is_free_running_and_scored_by_the_first_integer(monkeypatch):
    seen = []

    class Tok:
        eos_token_id = None

        def decode(self, ids):
            seen.append(list(ids)); return "42 apples, not 41"
    monkeypatch.setattr(f21, "ids", lambda tok, it: (torch.tensor([[1, 5, 9, 13]]), torch.tensor([[1, 5, 2, 13]]), None))
    monkeypatch.setattr(f21, "BLOCK", 16)
    out = f21.decode_items(tiny(), links(), Tok(), (3, 2), [{"id": "a", "gold": "42"}, {"id": "b", "gold": "41"}])
    assert [o["correct"] for o in out] == [True, False] and all(len(s) == f21.DECODE_MAX for s in seen)


def test_growth_loads_a_saved_state_and_names_its_bytes(monkeypatch, tmp_path):
    import hashlib
    monkeypatch.setattr(f21, "_links", lambda model, eps, d=None: links(0.0))
    L = links(0.05); f = tmp_path / "state-20.pt"; torch.save(L.state_dict(), f)
    L2, sha = f21.links_from_state(None, f)
    assert sha == hashlib.sha256(f.read_bytes()).hexdigest()
    assert all(torch.equal(a, b) for a, b in zip(L.state_dict().values(), L2.state_dict().values()))


def test_the_jitter_only_spread_is_the_useful_ledgers_three_held_out_means():
    import json
    useful = json.loads((f21.C.RESULTS / f"{f21.USEFUL_RUN}.json").read_text())
    assert math.isclose(f21.jitter_only_spread(useful), 1.2404311577575213, rel_tol=1e-12)
    fake = {"results": {"0": {"base": {"clean": [0, 1, 1, 1, 1], "seed:1": [9, 2, 2, 2, 2], "seed:2": [9, 3, 3, 3, 3]}}}}
    assert f21.jitter_only_spread(fake) == 1.0  # item 0 (the stage 0 item) is left out


def rep(seed, **kw):
    good = {"seed": seed, "status": "completed", "params_finite": True, "held_out_20": 1.3 + 0.1 * seed, "probe_finite": True,
            "cos_10": {"r_in": {"cos_median": 0.999}, "r_out_sr": {"cos_median": 0.98}, "r_out_rs": None},
            "decode_trained": 12, "decode_start": 3, "growth_20": {"first_hop_rel": 1e-5, "last_hop_rel": 2e-6}}
    return good | kw


def verdict(reps, spread=1.24):
    rules, v = f21.stop_rules(reps, spread)
    return v, sorted(k for k, r in rules.items() if r["stop"])


def test_stop_rules_continue_only_when_every_rule_passes():
    assert verdict([rep(0), rep(1), rep(2)]) == ("continue", [])


def test_stop_rule_1_held_out_disagreement():
    assert verdict([rep(0, held_out_20=1.0), rep(1, held_out_20=2.0), rep(2, held_out_20=4.0)]) == ("stop", ["1_held_out_disagreement"])
    assert verdict([rep(0, held_out_20=1.0), rep(1, held_out_20=2.0), rep(2, held_out_20=3.0)], spread=1.0) == ("continue", [])  # sd 1.0, not > 1.0
    assert verdict([rep(0), rep(1), rep(2, held_out_20=None)]) == ("stop", ["1_held_out_disagreement"])  # not evaluable
    assert verdict([rep(0), rep(1), rep(2)], spread=math.nan)[1] == ["1_held_out_disagreement"]


def test_stop_rule_2_seed_cosine_at_step_10():
    low = {"r_in": {"cos_median": 0.89}, "r_out_sr": {"cos_median": 0.99}}
    assert verdict([rep(0), rep(1, cos_10=low), rep(2)]) == ("stop", ["2_seed_cosine_at_10"])
    assert verdict([rep(0), rep(1, cos_10={"r_in": {"cos_median": 0.9}, "r_out_sr": {"cos_median": 0.9}}), rep(2)]) == ("continue", [])
    assert verdict([rep(0), rep(1, cos_10={"r_in": {"cos_median": 0.99}}), rep(2)])[1] == ["2_seed_cosine_at_10"]  # a link missing
    assert verdict([rep(0), rep(1), rep(2, cos_10=None)])[1] == ["2_seed_cosine_at_10"]  # state 10 not probed


def test_stop_rule_3_any_non_finite():
    assert verdict([rep(0), rep(1, status="stopped-nonfinite"), rep(2)])[1] == ["3_non_finite"]
    assert verdict([rep(0), rep(1), rep(2, params_finite=False)])[1] == ["3_non_finite"]
    nf = {"r_in": {"finite": False}, "r_out_sr": {"cos_median": 0.99}}
    assert verdict([rep(0, probe_finite=False, cos_10=nf), rep(1), rep(2)])[1] == ["2_seed_cosine_at_10", "3_non_finite"]
    assert verdict([rep(0, probe_finite=False), rep(1), rep(2)])[1] == ["3_non_finite"]  # a non-finite state other than 10


def test_stop_rule_4_decode_no_better_than_identity():
    assert verdict([rep(0), rep(1, decode_trained=3, decode_start=3), rep(2)]) == ("stop", ["4_decode_no_better_than_identity"])
    assert verdict([rep(0), rep(1), rep(2, decode_trained=0, decode_start=1)])[1] == ["4_decode_no_better_than_identity"]
    assert verdict([rep(0), rep(1), rep(2, decode_trained=None)])[1] == ["4_decode_no_better_than_identity"]


def test_fewer_than_three_replicates_is_a_stop():
    assert verdict([rep(0), rep(1)])[0] == "stop"


def test_replicate_inputs_read_the_ledgers():
    traj = {"run_id": "t", "config": {"jitter_seed": 1, "tag": "12x1-adamw-0.0005-n20-j1", "cell": "12x1", "opt": "adamw", "lr": 5e-4, "steps": 20},
            "results": {"status": "completed", "params_finite": True, "evals": [{"step": 0, "held_out_loss_mean": 8.5}, {"step": 20, "held_out_loss_mean": 1.4}],
                        "decode": {"trained": [{"correct": False, "text": "1"}] * 4, "start": [{"correct": False, "text": "1"}] * 4},
                        "decode32": {"trained": [{"correct": True, "text": "7"}, {"correct": True, "text": "8"}, {"correct": False, "text": "7"}],
                                     "start": [{"correct": False, "text": "0"}] * 3}}}
    ag = {"r_in": {"cos_median": 0.99}, "r_out_sr": {"cos_median": 0.97}, "r_out_rs": None}
    probe = {"run_id": "p", "config": {"tag": "12x1-adamw-0.0005-n20-j1"},
             "results": {"states": [{"state": 10, "agreement": ag}, {"state": 20, "agreement": {"r_in": {"finite": False}}}]}}
    g = {"first_hop_rel": 1e-5, "last_hop_rel": 1e-3}
    x = f21.replicate_inputs(traj, probe, g)
    assert x == {"seed": 1, "status": "completed", "params_finite": True, "held_out_20": 1.4, "cos_10": ag, "probe_finite": False,
                 "decode_trained": 2, "decode_start": 0, "growth_20": g,  # rule 4 counts the 32-item decode, not the 4
                 "identical_texts": {"trained": {"largest_identical_group": 2, "distinct": 2, "n": 3},
                                     "start": {"largest_identical_group": 3, "distinct": 1, "n": 3}}}
    for k, v in {"cell": "40x3", "opt": "sgd", "lr": 5e-5, "steps": 5}.items():  # option A's setup only
        with pytest.raises(AssertionError):
            f21.replicate_inputs({**traj, "config": {**traj["config"], k: v}}, probe, g)
    with pytest.raises(AssertionError):
        f21.replicate_inputs(traj, {**probe, "config": {"tag": "12x1-adamw-0.0005-n20-j2"}})
    with pytest.raises(AssertionError):
        f21.replicate_inputs({**traj, "config": {"jitter_seed": None, "tag": "12x1-adamw-0.0005-n20"}}, probe)


def test_stop_rule_5_links_that_ignore_their_thought():
    assert verdict([rep(0), rep(1, growth_20={"first_hop_rel": 1e-5, "last_hop_rel": 9e-8}), rep(2)]) == ("stop", ["5_links_ignore_their_thought"])
    assert verdict([rep(0), rep(1, growth_20={"first_hop_rel": 1.0, "last_hop_rel": 0.01}), rep(2)]) == ("continue", [])  # exactly 100x: not more
    assert verdict([rep(0), rep(1, growth_20={"first_hop_rel": 1e-5, "last_hop_rel": 0.0}), rep(2)])[1] == ["5_links_ignore_their_thought"]
    assert verdict([rep(0), rep(1, growth_20=None), rep(2)])[1] == ["5_links_ignore_their_thought"]  # no growth row
    assert verdict([rep(0), rep(1, growth_20={"first_hop_rel": math.nan, "last_hop_rel": 1e-5}), rep(2)])[1] == ["5_links_ignore_their_thought"]


def test_the_decode_set_is_32_new_questions():
    from common import synth_items
    d = f21.decode_set(synth_items(1, 20), synth_items(2, 4))
    assert len(d) == 32 and all(it["id"].startswith("s3-") for it in d)  # as ruled; one question repeats within it (31 distinct)
    with pytest.raises(AssertionError, match="overlap"):
        f21.decode_set(synth_items(3, 2), synth_items(2, 4))


def test_identical_texts_counts_the_largest_group():
    dec = [{"text": t} for t in ("5", "5", "5", "12", "7")]
    assert f21.identical_texts(dec) == {"largest_identical_group": 3, "distinct": 3, "n": 5}


def test_plain_decode_is_the_frozen_model_alone_from_the_full_or_masked_prefill(monkeypatch):
    from common import greedy
    asked = []

    class Tok:
        eos_token_id = None

        def decode(self, ids):
            return "13 left" if ids == ref else "no"

    def prefill(tok, q, mode, device):
        asked.append((q, mode)); return torch.tensor([[1, 5, 9, 13]]) if "some" in q else torch.tensor([[1, 5, 2, 13]])
    monkeypatch.setattr(f21.C, "prefill_ids", prefill)
    model = tiny(); items = [{"id": "x", "q": "Leo has 21 shells and gives away 8.", "gold": "13"}]
    ref, _ = greedy(model, model.get_input_embeddings()(torch.tensor([[1, 5, 2, 13]])), f21.DECODE_MAX, None)
    full = f21.plain_decode(model, Tok(), items, masked=False)
    masked = f21.plain_decode(model, Tok(), items, masked=True)
    assert asked == [(items[0]["q"], "cot"), ("Leo has some shells and gives away some.", "cot")]
    f21.plain_decode(model, Tok(), items, masked=False, mode="direct")
    assert asked[-1] == (items[0]["q"], "direct")
    assert full[0]["correct"] is True and full[0]["text"] == "13 left" and masked[0]["text"] == "no"
