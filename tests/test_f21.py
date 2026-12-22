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
