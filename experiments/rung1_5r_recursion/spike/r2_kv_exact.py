"""SYN-WO-1000 spike round 2, step 3 (§10.3): exactness of the consolidated checkpointed K/V against naive autograd.
CPU fp32, the real model, perturbed links (every path carries gradient), one item: naive vs ckpt at block 0 (round 1),
and at each --blocks value. Records loss and, per link parameter, max |Δgrad| / max |grad| against naive."""
import argparse
import torch
import common as C
from rounds import Links, episode
from q3_memory import calib_scale


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--cell", default="12x2"); ap.add_argument("--blocks", default="4,16")
    a = ap.parse_args(); m, r = map(int, a.cell.split("x"))
    tok, model = C.load("cpu", "fp32")
    items = C.synth_items(0, 8); it = items[1]
    scale, _, _ = calib_scale(tok, model, items, "cpu")
    full = C.prefill_ids(tok, it["q"], "cot", "cpu"); masked = C.prefill_ids(tok, C.mask_q(it["q"]), "cot", "cpu")
    y = tok(" " + it["gold"], return_tensors="pt", add_special_tokens=False).input_ids

    def run(mode, block):
        torch.manual_seed(0); L = Links(model.config.hidden_size, scale)
        g = torch.Generator().manual_seed(1)
        with torch.no_grad():
            for p in L.parameters(): p.add_(0.01 * torch.randn(p.shape, generator=g))
        t0 = C.now("cpu"); out = episode(model, L, full, masked, m, r, mode=mode, y_ids=y, block=block); out["loss"].backward()
        return float(out["loss"].detach()), {n: p.grad.clone() for n, p in L.named_parameters()}, round(C.now("cpu") - t0, 1)

    ref_loss, ref_g, ref_s = run("naive", 0)
    rows = [{"mode": "naive", "block": 0, "loss": ref_loss, "seconds": ref_s}]
    for b in [0] + [int(x) for x in a.blocks.split(",")]:
        loss, g, s = run("ckpt", b)
        rel = {n: float((g[n] - ref_g[n]).abs().max() / ref_g[n].abs().max().clamp_min(1e-30)) for n in ref_g}
        rows.append({"mode": "ckpt", "block": b, "loss": loss, "loss_equal": loss == ref_loss, "max_rel_grad_diff": max(rel.values()),
                     "grads_bitwise_equal": all(torch.equal(g[n], ref_g[n]) for n in ref_g), "seconds": s})
        print(rows[-1], flush=True)
    C.ledger("r2-kv-exact", {"device": "cpu", "dtype": "fp32", "cell": a.cell, "links": "perturbed 0.01*randn seed 1", "item": it["id"]},
             {"rows": rows}, seeds={"items": 0, "torch": 0, "perturbation": 1})


if __name__ == "__main__":
    C.guarded("r2-kv-exact", main)
