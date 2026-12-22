"""ROUND-SPEC §9 stabilizer (experiments/rung1_5r_recursion/stabilizer.py), CPU, on a tiny Granite through the real
episode code: per-episode clipping, the per-hop gradient-norm log, the hard stop, and the training-ledger guard.
The real-model smoke test at (12, 1) runs only with SYN_REAL_MODEL=1 (it loads the 2B model in fp32)."""
import math
import os
import sys
from pathlib import Path

import pytest
import torch
from transformers import GraniteConfig, GraniteForCausalLM

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments" / "rung1_5r_recursion" / "spike"))
import common as C  # noqa: E402
import stabilizer as S  # noqa: E402
import xpu_attn  # noqa: E402,F401
from rounds import Links, episode  # noqa: E402

D, M, R = 64, 3, 2


def tiny():
    torch.manual_seed(0)
    cfg = GraniteConfig(vocab_size=97, hidden_size=D, intermediate_size=128, num_hidden_layers=2, num_attention_heads=8,
                        num_key_value_heads=2, max_position_embeddings=512, embedding_multiplier=12.0, logits_scaling=8.0,
                        attention_multiplier=0.125, residual_multiplier=0.5)
    m = GraniteForCausalLM(cfg).eval(); m.set_attn_implementation("eager_decomposed")
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def links(eps=1e-2):
    torch.manual_seed(1); L = Links(D, 0.5)
    with torch.no_grad():
        for p in L.parameters():
            p.add_(eps * torch.randn(p.shape))
    return L


IDS = torch.randint(0, 97, (1, 9), generator=torch.Generator().manual_seed(2))
Y = torch.tensor([[5, 7]])


def ep(model, L, hops):
    return episode(model, L, IDS, IDS[:, :6], M, R, mode="ckpt", cap=hops, y_ids=Y, block=2)


def global_norm(L):
    return math.sqrt(sum(float(p.grad.double().norm()) ** 2 for p in L.parameters() if p.grad is not None))


def test_clip_record_and_hop_log():
    model, L = tiny(), links(); hops = S.HopNorms()
    rec = S.backward(ep(model, L, hops)["loss"], L, hops, clip=1e-3)
    assert rec["clipped"] and rec["grad_norm"] > 1e-3 and 0 < rec["clip_factor"] < 1
    assert math.isclose(global_norm(L), 1e-3, rel_tol=1e-6)
    # every latent hop with a gradient is logged once: m thoughts per role per round, one agent hand-off per round,
    # one round hand-off per round after the first
    assert len(rec["hop_grad_norms"]) == 2 * M * R + R + (R - 1)
    assert all(h["finite"] and h["norm"] >= 0 for h in rec["hop_grad_norms"])


def test_unclipped_gradient_is_the_plain_gradient():
    model = tiny(); L1, L2 = links(), links(); hops = S.HopNorms()
    rec = S.backward(ep(model, L1, hops)["loss"], L1, hops, clip=1e12)
    ep(model, L2, None)["loss"].backward()
    assert not rec["clipped"] and rec["clip_factor"] == 1.0
    for p, q in zip(L1.parameters(), L2.parameters()):
        torch.testing.assert_close(p.grad, q.grad, rtol=1e-6, atol=0)


def test_accumulates_clipped_episodes():
    model, L = tiny(), links()
    for _ in range(2):
        hops = S.HopNorms(); S.backward(ep(model, L, hops)["loss"], L, hops, clip=1e-3)
    assert math.isclose(global_norm(L), 2e-3, rel_tol=1e-6)  # the same episode twice: two unit-scaled copies


def test_hop_norms_forwards_to_the_capture_tap():
    seen = []

    class Cap:
        def tap(self, t, **kw):
            seen.append(kw["hop_kind"])
    model, L = tiny(), links(); hops = S.HopNorms(inner=Cap())
    S.backward(ep(model, L, hops)["loss"], L, hops)
    assert seen.count("inner-step") == 2 * M * R and len(seen) == 2 * M * R + R + (R - 1)


def test_hard_stop_on_nonfinite_loss():
    model, L = tiny(), links(); hops = S.HopNorms()
    loss = ep(model, L, hops)["loss"] * float("inf")
    with pytest.raises(S.NonFiniteStop) as e:
        S.backward(loss, L, hops)
    assert e.value.record["reason"] == "non-finite loss" and "hop_grad_norms" in e.value.record
    assert all(p.grad is None for p in L.parameters())  # nothing was accumulated


def test_hard_stop_on_nonfinite_gradient_with_finite_loss():
    model, L = tiny(), links(); hops = S.HopNorms()
    loss = ep(model, L, hops)["loss"] + torch.sqrt(L.r_in.w2.weight.abs().sum() * 0)  # +0 forward, inf/nan backward
    assert math.isfinite(float(loss.detach()))
    with pytest.raises(S.NonFiniteStop) as e:
        S.backward(loss, L, hops)
    assert e.value.record["reason"] == "non-finite gradient" and "r_in.w2.weight" in e.value.record["params"]
    assert all(p.grad is None for p in L.parameters())


def test_hard_stop_on_nonfinite_hop_with_finite_link_grads():
    model, L = tiny(), links(); hops = S.HopNorms()
    hops.log.append({"hop": "inner-step:r1:s0:sender", "norm": math.inf, "finite": False})
    with pytest.raises(S.NonFiniteStop) as e:
        S.backward(ep(model, L, hops)["loss"], L, hops)
    assert e.value.record["hops"] == ["inner-step:r1:s0:sender"] and e.value.record["params"] == []
    assert all(p.grad is None for p in L.parameters())


def test_hop_hook_detects_a_nonfinite_gradient():
    hops = S.HopNorms(); t = torch.ones(3, requires_grad=True); x = t * 1.0
    hops.tap(x, hop_kind="inner-step", round=1, step=0, sender_role="sender")
    (x * torch.tensor([1.0, float("inf"), 1.0])).sum().backward()
    assert hops.log == [{"hop": "inner-step:r1:s0:sender", "norm": math.inf, "finite": False}]


def test_a_reused_tap_starts_each_episode_empty():
    model, L = tiny(), links(); hops = S.HopNorms()
    r1 = S.backward(ep(model, L, hops)["loss"], L, hops)
    r2 = S.backward(ep(model, L, hops)["loss"], L, hops)
    assert len(r1["hop_grad_norms"]) == len(r2["hop_grad_norms"]) == 2 * M * R + R + (R - 1) and hops.log == []


@pytest.fixture
def ledger_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "RESULTS", tmp_path)
    monkeypatch.setattr(C, "_RUN", {})
    return tmp_path


def test_training_ledger_requires_step_records(ledger_dir):
    with pytest.raises(ValueError):
        C.ledger("t", {"kind": "training"}, {"steps": []})
    with pytest.raises(ValueError):
        C.ledger("t", {"kind": "training"}, {"steps": [{"loss": 1.0, "grad_norm": 2.0, "clip": 1.0}]})
    with pytest.raises(ValueError):
        C.ledger("t", {"kind": "training"}, {"steps": [{"loss": 1.0, "grad_norm": 2.0, "clip": 1.0, "hop_grad_norms": []}]})
    C.ledger("t", {"kind": "training"}, {"steps": [{"loss": 1.0, "grad_norm": 2.0, "clip": 1.0, "hop_grad_norms": [{"hop": "h", "norm": 1.0, "finite": True}]}]})
    C.ledger("t", {"kind": "training"}, {"steps": [{"reason": "non-finite loss", "hop_grad_norms": []}]})  # a hard stop
    C.ledger("t", {"kind": "probe"}, {})  # other kinds are not training ledgers


@pytest.mark.skipif(os.environ.get("SYN_REAL_MODEL") != "1", reason="loads granite-3.3-2b in fp32 on CPU (~10 GB, minutes)")
def test_real_model_clipped_steps_stay_finite_at_12x1():
    import s1_smoke
    out = s1_smoke.smoke(steps=2, accum=2)
    assert out["status"] == "completed" and all(math.isfinite(s["loss"]) for s in out["steps"])
    assert all(s["clipped"] for s in out["steps"]) and out["params_finite"]
