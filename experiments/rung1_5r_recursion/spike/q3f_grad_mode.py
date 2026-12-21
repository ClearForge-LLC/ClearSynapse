"""SYN-WO-1000 spike Q3f: where does the grad-enabled forward first differ from the no-grad one? (F-2, follows Q3c C)
  base: the frozen model alone on the full prompt, no_grad vs enable_grad: last hidden state and logits, torch.equal;
        then the same with inputs_embeds that require grad.
  rig:  episode at identity links, small cell, naive mode, no_grad vs grad: first differing hop, and the element at the max diff.
Runs on --device xpu (bf16) or cpu (--dtype fp32|bf16)."""
import argparse
import torch
import common as C
from rounds import Links, episode
from q3_memory import calib_scale


class Rec:
    def __init__(self): self.t = []
    def tap(self, t, **kw): self.t.append(t.detach().float().cpu())


def diff(x, y):
    if torch.equal(x, y):
        return None
    d = (x - y).abs(); i = int(d.argmax())
    return {"max_abs": float(d.max()), "n_diff": int((d > 0).sum()), "numel": d.numel(), "at_max": [float(x.flatten()[i]), float(y.flatten()[i])]}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--device", default="xpu"); ap.add_argument("--dtype", default="bf16")
    ap.add_argument("--m", type=int, default=4); a = ap.parse_args(); dev = a.device
    tok, model = C.load(dev, a.dtype)
    items = C.synth_items(0, 8); it = items[1]
    full = C.prefill_ids(tok, it["q"], "cot", dev); masked = C.prefill_ids(tok, C.mask_q(it["q"]), "cot", dev)
    y = tok(" " + it["gold"], return_tensors="pt", add_special_tokens=False).input_ids.to(dev)
    res = {}
    outs = {}
    for g in (False, True):
        with torch.set_grad_enabled(g):
            o = model(input_ids=full, output_hidden_states=True)
        outs[g] = (o.hidden_states[-1].detach().float().cpu(), o.logits.detach().float().cpu())
    e = model.get_input_embeddings()(full).detach()
    with torch.enable_grad():  # the same frozen forward, but its input requires grad (as the links' output does in training)
        o = model(inputs_embeds=e.clone().requires_grad_(True), output_hidden_states=True)
    with torch.no_grad():
        o0 = model(inputs_embeds=e, output_hidden_states=True)
    res["base_hidden_input_requires_grad"] = diff(o0.hidden_states[-1].float().cpu(), o.hidden_states[-1].detach().float().cpu())
    print("[base, input requires grad]", res["base_hidden_input_requires_grad"], flush=True)
    res["base_hidden_nograd_vs_grad"] = diff(outs[False][0], outs[True][0])
    res["base_logits_nograd_vs_grad"] = diff(outs[False][1], outs[True][1])
    print("[base]", res["base_hidden_nograd_vs_grad"], res["base_logits_nograd_vs_grad"], flush=True)
    scale, _, _ = calib_scale(tok, model, items, dev)
    torch.manual_seed(0); L = Links(model.config.hidden_size, scale).to(dev)
    recs, losses = {}, {}
    for g in (False, True):
        rec = Rec()
        with torch.set_grad_enabled(g):
            out = episode(model, L, full, masked, a.m, 1, mode="naive", cap=rec, y_ids=y)
        recs[g], losses[g] = rec, float(out["loss"].detach())
    first = next(({"hop": i, "of": len(recs[False].t), **diff(x, z)} for i, (x, z) in enumerate(zip(recs[False].t, recs[True].t)) if not torch.equal(x, z)), None)
    res["rig_identity"] = {"m": a.m, "rounds": 1, "loss_nograd": losses[False], "loss_grad": losses[True], "first_diff": first}
    print("[rig]", res["rig_identity"], flush=True)
    C.ledger("q3f-grad-mode", {"device": dev, "dtype": a.dtype, "item": it["id"], "m": a.m, "links": "identity", "mode": "naive"}, res,
             seeds={"items": 0, "torch": 0})


if __name__ == "__main__":
    C.guarded("q3f-grad-mode", main)
