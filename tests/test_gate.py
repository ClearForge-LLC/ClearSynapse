"""B (architect ruling): the attention gate on the receiver's latent positions, additive bias log g."""
import math
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "rung1_5r_recursion" / "spike"))
from test_f21 import links, tiny  # noqa: E402
from rounds import Role, episode  # noqa: E402

FULL, MASKED = torch.tensor([[1, 5, 9, 13]]), torch.tensor([[1, 5, 2, 13]])


def run(gate, mode="ckpt", rounds=2, **kw):
    with torch.no_grad():
        return episode(tiny(), links(), FULL, MASKED, 3, rounds, mode=mode, block=16, gate=gate, **kw)


@pytest.mark.parametrize("mode", ["ckpt", "naive"])
def test_gate_1_through_the_mask_path_is_todays_episode_exactly(mode):
    for kw in ({"decode_max": 6}, {"y_ids": torch.tensor([[7, 8]])}):
        a, b = run(None, mode, **kw), run(1.0, mode, **kw)
        assert torch.equal(a["logits_last"], b["logits_last"]) and a["decoded_ids"] == b["decoded_ids"]
        assert (a["loss"] is None) or torch.equal(a["loss"], b["loss"])


def test_a_gate_below_1_changes_the_episode_and_tends_to_gate_0():
    base, g0 = run(None)["logits_last"], run(0.0)["logits_last"]
    d = [float((run(g)["logits_last"] - g0).abs().max()) for g in (1e-1, 1e-3, 1e-6)]
    assert not torch.equal(run(0.5)["logits_last"], base) and d[0] > d[1] > d[2] and d[2] < 1e-4


def test_the_mask_is_causal_and_scales_only_latent_keys_for_later_queries():
    R = Role("receiver", tiny(), "ckpt")
    R.length, R.latent, R.gate = 4, [False, False, True, True, False, True, False], 0.01
    m = R.gate_mask(3, torch.float32, "cpu")  # queries at positions 4, 5, 6 over keys 0..6
    lo, lg = torch.finfo(torch.float32).min, float(torch.tensor(math.log(0.01)))
    assert m.shape == (3, 7)
    assert m[0].tolist() == [0, 0, lg, lg, 0, lo, lo]   # position 4: latent keys 2, 3 scaled; 5, 6 in the future
    assert m[1].tolist() == [0, 0, lg, lg, 0, 0, lo]    # position 5 is latent: it sees itself unscaled
    assert m[2].tolist() == [0, 0, lg, lg, 0, lg, 0]    # position 6: key 5 is latent and earlier
    R.gate = 0.0
    assert R.gate_mask(3, torch.float32, "cpu")[2].tolist() == [0, 0, lo, lo, 0, lo, 0]


def test_the_episode_marks_the_receivers_hand_off_and_thoughts_latent(monkeypatch):
    seen = {}
    real = Role.forward

    def spy(self, embeds, latent=False):
        out = real(self, embeds, latent); seen[self.name] = list(self.latent); return out
    monkeypatch.setattr(Role, "forward", spy)
    run(1.0, rounds=1, decode_max=2)
    assert seen["receiver"] == [False] * 4 + [True] * 3 + [True] * 3 + [False] * 2  # prompt, hand-off, thoughts, decode


def test_gate_1_goes_through_the_mask_path(monkeypatch):
    calls = []
    real = Role.gate_mask
    monkeypatch.setattr(Role, "gate_mask", lambda self, *a: calls.append(self.name) or real(self, *a))
    run(1.0, rounds=1, decode_max=2)
    assert calls and set(calls) == {"receiver"}
    calls.clear(); run(None, rounds=1, decode_max=2)
    assert calls == []
