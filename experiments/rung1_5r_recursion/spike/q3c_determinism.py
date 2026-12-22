"""SYN-WO-1000 spike Q3c: where does run-to-run variation on the B70 come from? (follows Q3b; settles H1 / F-2)

  A. link ops alone: links.inner / out_sr on one fixed input, 20 calls on xpu, bitwise equal?
  B. two no-grad naive forwards, CPU-seeded perturbed links: per-hop hidden states; first hop where they differ and by how much.
  C. grad-enabled vs no-grad forward (same mode, same links), at identity and perturbed: loss, and first differing hop.
  D. (40, 3) at identity links, ckpt, with grad on the B70: count NaN vs inf in each link gradient.
Hop states are recorded through the capture-tap interface (a list-backed stand-in), so the rig code is unchanged.
"""
import torch
import common as C
from rounds import Links, episode
from q3_memory import MARGIN_GIB, calib_scale


class Rec:  # stand-in for CaptureWriter.tap: keeps the hop tensors in order
    def __init__(self): self.t = []
    def tap(self, t, **kw): self.t.append(t.detach().float().cpu())


def first_diff(a, b):
    for i, (x, y) in enumerate(zip(a.t, b.t)):
        if not torch.equal(x, y):
            return {"hop": i, "of": len(a.t), "max_abs": float((x - y).abs().max()), "ref_norm": float(x.norm())}
    return None


def main():
    dev = "xpu"
    free, total = torch.xpu.mem_get_info()
    tok, model = C.load(dev, "bf16")
    torch.xpu.set_per_process_memory_fraction((free - int(MARGIN_GIB * 2**30)) / total)
    items = C.synth_items(0, 8); it = items[1]
    scale, _, _ = calib_scale(tok, model, items, dev)
    full = C.prefill_ids(tok, it["q"], "cot", dev); masked = C.prefill_ids(tok, C.mask_q(it["q"]), "cot", dev)
    y = tok(" " + it["gold"], return_tensors="pt", add_special_tokens=False).input_ids.to(dev)

    def links(perturb):
        torch.manual_seed(0); L = Links(model.config.hidden_size, scale)
        if perturb:
            g = torch.Generator().manual_seed(1)
            with torch.no_grad():
                for p in L.parameters(): p.add_(0.01 * torch.randn(p.shape, generator=g))
        return L.to(dev)

    res = {}
    L = links(True)
    x = torch.randn(1, 12, model.config.hidden_size, generator=torch.Generator().manual_seed(2)).to(dev, torch.bfloat16) * 700
    with torch.no_grad():
        ref_in, ref_out = L.inner(x), L.out_sr(x)
        res["A_link_ops_bitwise_20_calls"] = all(torch.equal(L.inner(x), ref_in) and torch.equal(L.out_sr(x), ref_out) for _ in range(20))
    print("[A]", res["A_link_ops_bitwise_20_calls"], flush=True)

    def run(L, grad, m=12, r=2):
        rec = Rec()
        with torch.set_grad_enabled(grad):
            out = episode(model, L, full, masked, m, r, mode="naive", cap=rec, y_ids=y)
        return float(out["loss"].detach()), rec

    for tag, pert in [("perturbed", True), ("identity", False)]:
        L = links(pert)
        la, ra = run(L, False); lb, rb = run(L, False); lg, rg = run(L, True); lg2, rg2 = run(L, True)
        res[f"B_{tag}_nograd_twice"] = {"loss": [la, lb], "first_diff": first_diff(ra, rb)}
        res[f"C_{tag}_grad_vs_nograd"] = {"loss_nograd": la, "loss_grad": [lg, lg2], "first_diff_grad_vs_nograd": first_diff(ra, rg),
                                          "first_diff_grad_twice": first_diff(rg, rg2)}
        print(f"[B/C {tag}]", res[f"B_{tag}_nograd_twice"], res[f"C_{tag}_grad_vs_nograd"], flush=True)
        del L; torch.xpu.empty_cache()

    L = links(False)
    out = episode(model, L, full, masked, 40, 3, mode="ckpt", y_ids=y); out["loss"].backward()
    res["D_40_3_identity_grads"] = {"loss": float(out["loss"].detach()),
                                    **{n: {"nan": int(torch.isnan(p.grad).sum()), "inf": int(torch.isinf(p.grad).sum()), "numel": p.grad.numel()}
                                       for n, p in L.named_parameters() if p.grad is not None and n.endswith("weight")}}
    print("[D]", res["D_40_3_identity_grads"], flush=True)
    C.ledger("q3c-determinism", {"item": it["id"], "cells": {"B,C": "m=12 r=2 naive", "D": "m=40 r=3 ckpt identity"},
                                 "perturbation": "0.01*randn, CPU generator seed 1", "scale": scale}, res, seeds={"items": 0, "torch": 0, "perturbation": 1, "x": 2})


if __name__ == "__main__":
    C.guarded("q3c-determinism", main)
