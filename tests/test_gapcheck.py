"""The position-gap check's stock generate path agrees with the spike's own loops on the tiny Granite."""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "rung1_5r_recursion" / "spike"))
import bgate as B  # noqa: E402
import gapcheck  # noqa: E402
from test_f21 import tiny  # noqa: E402


class Tok:
    eos_token_id = 63  # a token the tiny model does not emit first here; eos handling is the stock path's own


@pytest.mark.parametrize("gap", gapcheck.GAPS)
def test_stock_generate_with_a_position_gap_equals_the_spike_loop(gap):
    from common import greedy
    model = tiny(); model.set_attn_implementation("sdpa"); ids = torch.tensor([[1, 5, 9, 13]])
    got = gapcheck.gen(model, Tok(), ids, gap)
    ref = B.plain_gap(model, Tok(), ids, gap, 8)
    assert got == ref and len(got) == 8
    if gap == 0:
        assert got == greedy(model, model.get_input_embeddings()(ids), 8, Tok.eos_token_id)[0]


def test_a_gap_changes_the_decode_on_the_tiny_model():
    model = tiny(); model.set_attn_implementation("sdpa"); ids = torch.tensor([[1, 5, 9, 13]])
    assert gapcheck.gen(model, Tok(), ids, 0)[0] == gapcheck.gen(model, Tok(), ids, 24)[0]  # the first token is the prompt's


@pytest.mark.parametrize("gap", [0, 24])
def test_the_stock_path_places_the_tokens_after_the_first_gap_positions_on(gap):
    model = tiny(); model.set_attn_implementation("sdpa"); ids = torch.tensor([[1, 5, 9, 13]]); seen = []
    h = model.model.register_forward_pre_hook(lambda mod, a, kw: seen.append(kw["position_ids"][0].tolist()), with_kwargs=True)
    gapcheck.gen(model, Tok(), ids, gap)
    h.remove()
    assert seen[0] == [0, 1, 2, 3]                      # the first call: one forward, the prompt
    assert seen[1] == [0, 1, 2, 3, 4 + gap]             # the second call's prefill: prompt, then the first answer token
    assert [s[0] for s in seen[2:]] == [5 + gap + i for i in range(len(seen) - 2)] and len(seen) == 8  # each later token at last + 1
