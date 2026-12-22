"""SYN-WO-1000 spike round 2, step 1 (§10.1): the narrowest reproduction of the B70 bf16 gradient blow-up.

r2_nan_isolate showed that at (40, 3) the hop gradient jumps x4e19 in ONE backward step: from the receiver's last
thought h39 (the readout) to the one before it, h38. This replays the episode without grad (naive mode, identity
links) and stops at the last link call, keeping the receiver's cache and h38. Then it runs that one step alone:
  h39 = base(R_in(h38) | the receiver's context),  loss = CE(lm_head(h39) / logits_scaling, first answer token)
with grad, retaining the gradient at every layer's hidden state. Records max |grad| per layer, top to bottom, and
at R_in's output and at h38. Run on --device/--dtype to compare the B70 bf16 with the CPU.
"""
import argparse
import torch
import torch.nn.functional as F
import common as C
import rounds
from rounds import Links, episode
from q3_memory import calib_scale


class Stop(Exception):
    pass


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--device", default="xpu"); ap.add_argument("--dtype", default="bf16")
    ap.add_argument("--cell", default="40x3"); ap.add_argument("--kv-grad", action="store_true",
                    help="past K/V as grad-requiring leaves, as in the full backward (they depend on the links there)")
    ap.add_argument("--answer-forward", action="store_true", help="the CE as episode() computes it: h39 plus the teacher-forced answer tokens")
    a = ap.parse_args(); dev = a.device; m, r = map(int, a.cell.split("x"))
    tok, model = C.load(dev, a.dtype)
    items = C.synth_items(0, 8); it = items[1]
    scale, _, _ = calib_scale(tok, model, items, dev)
    full = C.prefill_ids(tok, it["q"], "cot", dev); masked = C.prefill_ids(tok, C.mask_q(it["q"]), "cot", dev)
    y = tok(" " + it["gold"], return_tensors="pt", add_special_tokens=False).input_ids.to(dev)
    torch.manual_seed(0); L = Links(model.config.hidden_size, scale).to(dev)
    roles, calls, last = [], [0], 2 * m * r  # inner() is called once per latent step: m per role per round
    Role0 = rounds.Role

    class Tracked(Role0):
        def __init__(self, *x, **k):
            super().__init__(*x, **k); roles.append(self)
    inner0 = L.inner

    def inner(h):
        calls[0] += 1
        if calls[0] == last:
            raise Stop(h)
        return inner0(h)
    rounds.Role, L.inner = Tracked, inner
    try:
        with torch.no_grad():
            episode(model, L, full, masked, m, r, mode="naive", y_ids=y)
        raise SystemExit("never reached the last link call")
    except Stop as s:
        h38 = s.args[0]
    finally:
        rounds.Role, L.inner = Role0, inner0
    R = roles[1]
    kv = []
    if a.kv_grad:
        for lay in R.cache.layers:
            lay.keys = lay.keys.detach().clone().requires_grad_(True); lay.values = lay.values.detach().clone().requires_grad_(True)
            kv += [lay.keys, lay.values]
    h = h38.detach().clone().requires_grad_(True)
    e = L.inner(h); e.retain_grad()
    eb = e.to(model.dtype)
    out = model.model(inputs_embeds=eb, past_key_values=R.cache, use_cache=True, output_hidden_states=True)
    hs = list(out.hidden_states)
    for t in hs:
        t.retain_grad()
    if a.answer_forward and y.shape[1] > 1:  # exactly episode()'s CE: [h39, answer tokens 0..n-2] -> answer tokens 0..n-1
        hy = model.model(inputs_embeds=model.get_input_embeddings()(y[:, :-1]), past_key_values=R.cache, use_cache=True).last_hidden_state
        hy.retain_grad()
        hsel = torch.cat([out.last_hidden_state[:, -1:], hy], 1)
        loss = F.cross_entropy((model.lm_head(hsel) / model.config.logits_scaling)[0].float(), y[0])
    else:
        loss = F.cross_entropy((model.lm_head(out.last_hidden_state[:, -1]) / model.config.logits_scaling).float(), y[0, :1])
    loss.backward()
    mx = lambda t: float(t.grad.float().abs().max()) if t.grad is not None and torch.isfinite(t.grad).all() else ("non-finite" if t.grad is not None else None)
    res = {"context_len": R.length, "h38_norm": float(h38.float().norm()), "loss": float(loss),
           "grad_max_by_hidden_state_top_down": [{"index": i, "max_abs": mx(hs[i])} for i in range(len(hs) - 1, -1, -1)],
           "grad_max_at_link_output_e": mx(e), "grad_max_at_h38": mx(h), "kv_grad": a.kv_grad, "answer_forward": a.answer_forward, "answer_tokens": y.shape[1],
           "grad_max_at_past_kv": max((mx(t) for t in kv if isinstance(mx(t), float)), default=None),
           "past_kv_nonfinite": sum(1 for t in kv if mx(t) == "non-finite")}
    print(res, flush=True)
    C.ledger("r2-one-step", {"device": dev, "dtype": a.dtype, "cell": a.cell, "step": "receiver, last round, last latent step", "kv_grad": a.kv_grad, "answer_forward": a.answer_forward,
                             "links": "identity", "item": it["id"], "scale": scale}, res, seeds={"items": 0, "torch": 0})


if __name__ == "__main__":
    C.guarded("r2-one-step", main)
