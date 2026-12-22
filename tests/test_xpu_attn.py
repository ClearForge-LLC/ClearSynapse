"""F-15 check as a suite test (architect ruling on PR 6), CPU-runnable: the "eager_decomposed" attention (the B70
workaround, spike/xpu_attn.py) must equal Granite's eager attention, causal mask included. Its first version had no
mask (a custom attention name gets none unless its mask builder is registered too) and passed a loss-only check."""
import sys
from pathlib import Path

import torch
from transformers import GraniteConfig, GraniteForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "rung1_5r_recursion" / "spike"))
import xpu_attn  # noqa: E402,F401  (registers "eager_decomposed")


def tiny(attn):
    torch.manual_seed(0)
    cfg = GraniteConfig(vocab_size=97, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=8,
                        num_key_value_heads=2, max_position_embeddings=512, embedding_multiplier=12.0, logits_scaling=8.0,
                        attention_multiplier=0.125, residual_multiplier=0.5)
    m = GraniteForCausalLM(cfg).eval()
    m.set_attn_implementation(attn)
    return m


IDS = torch.randint(0, 97, (1, 300), generator=torch.Generator().manual_seed(1))


def test_prefill_equals_eager():
    with torch.no_grad():
        a, b = tiny("eager")(IDS).logits, tiny("eager_decomposed")(IDS).logits
    torch.testing.assert_close(b, a, rtol=1e-5, atol=1e-5)


def test_cached_multi_token_step_equals_eager():
    outs = []
    for attn in ("eager", "eager_decomposed"):
        m = tiny(attn)
        with torch.no_grad():
            past = m(IDS[:, :290], use_cache=True).past_key_values
            outs.append(m(IDS[:, 290:], past_key_values=past, use_cache=True).logits)
    torch.testing.assert_close(outs[1], outs[0], rtol=1e-5, atol=1e-5)


def test_causal_later_tokens_do_not_reach_earlier_positions():
    m, ids2 = tiny("eager_decomposed"), IDS.clone()
    ids2[0, 200:] = (ids2[0, 200:] + 1) % 97
    with torch.no_grad():
        a, b = m(IDS).logits, m(ids2).logits
    torch.testing.assert_close(b[:, :200], a[:, :200], rtol=0, atol=0)


def test_gradients_equal_eager():
    """q_proj and k_proj reach the loss only through the softmax, so their gradients check its backward."""
    grads = []
    for attn in ("eager", "eager_decomposed"):
        m = tiny(attn)
        e = m.get_input_embeddings()(IDS).detach().requires_grad_(True)
        m(inputs_embeds=e).logits[0, -5:].float().logsumexp(-1).sum().backward()
        grads.append([e.grad] + [p.grad for n, p in m.named_parameters() if n.endswith(("q_proj.weight", "k_proj.weight"))])
    assert len(grads[0]) == 5
    for g1, g0 in zip(grads[1], grads[0]):
        torch.testing.assert_close(g1, g0, rtol=1e-4, atol=1e-7)


def test_backward_never_reaches_the_softmax_backward_kernel():
    """The point of the workaround on the B70 (its fp32 softmax backward is broken): no SoftmaxBackward node in the
    graph. Numerically, torch.softmax in its place would pass every test above on CPU."""
    class M:
        num_key_value_groups, training = 2, False
    q, k, v = (torch.randn(1, 4, 6, 8, requires_grad=True), torch.randn(1, 2, 6, 8, requires_grad=True), torch.randn(1, 2, 6, 8))
    out, _ = xpu_attn.eager_decomposed(M(), q, k, v, None, 0.125)
    seen, stack = set(), [out.grad_fn]
    while stack:
        n = stack.pop()
        if n is None or n in seen:
            continue
        seen.add(n); stack += [f for f, _ in n.next_functions]
    names = {n.name() for n in seen}
    assert "MatmulBackward0" in names or "BmmBackward0" in names or "UnsafeViewBackward0" in names  # the walk saw the graph
    assert not any("Softmax" in x for x in names), names
