"""SYN-WO-1000 spike Q3b: gradient health and determinism of the end-to-end CE on the B70 (bf16 base, fp32 links).

Part A (determinism, adversarial finding H1): links perturbed off identity with noise drawn on the CPU (so every
run gets bit-identical links), m=12, r=2, one item. Loss and link gradients for naive twice and ckpt twice, and
forward-only losses. Separates run-to-run non-determinism from a naive/ckpt difference.
Part B (gradient health): Q3's memory ramp carried one set of links across optimizer steps and its loss went NaN
after the m=80, r=1 cell. Here every cell starts from fresh identity links, no optimizer step: loss, whether every
link gradient is finite, and the gradient norm per link weight. (An fp32 base does not fit beside the resident
service, so no fp32 comparison on the B70; the CPU fp32 check is recorded in FEEDBACK.)
"""
import torch
import common as C
from rounds import Links, episode
from q3_memory import MARGIN_GIB, calib_scale

CELLS = [(12, 1), (40, 1), (80, 1), (12, 3), (40, 3), (80, 3)]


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
        torch.manual_seed(0); L = Links(model.config.hidden_size, scale)  # init and noise on CPU: identical every call
        if perturb:
            g = torch.Generator().manual_seed(1)
            with torch.no_grad():
                for p in L.parameters(): p.add_(0.01 * torch.randn(p.shape, generator=g))
        return L.to(dev)

    def grads(L):
        return {n: (p.grad.detach().float().clone() if p.grad is not None else None) for n, p in L.named_parameters()}

    det = {}
    for tag, mode in [("naive_a", "naive"), ("naive_b", "naive"), ("ckpt_a", "ckpt"), ("ckpt_b", "ckpt")]:
        L = links(True)
        with torch.no_grad():
            fwd = float(episode(model, L, full, masked, 12, 2, mode=mode, y_ids=y)["loss"])
        out = episode(model, L, full, masked, 12, 2, mode=mode, y_ids=y); out["loss"].backward()
        det[tag] = {"loss_fwd_only": fwd, "loss_with_grad": float(out["loss"].detach()), "g": grads(L)}
        del L, out; torch.xpu.empty_cache()

    def rel(a, b):
        return max(float((det[a]["g"][k] - det[b]["g"][k]).norm() / (det[a]["g"][k].norm() + 1e-12)) for k in det[a]["g"] if det[a]["g"][k] is not None)
    determinism = {t: {k: v for k, v in d.items() if k != "g"} for t, d in det.items()}
    determinism["max_rel_grad_diff"] = {"naive_a_vs_naive_b": rel("naive_a", "naive_b"), "ckpt_a_vs_ckpt_b": rel("ckpt_a", "ckpt_b"),
                                        "naive_a_vs_ckpt_a": rel("naive_a", "ckpt_a")}
    print(f"[determinism] {determinism}", flush=True)
    del det

    rows = []
    for m, r in CELLS:
        L = links(False)
        out = episode(model, L, full, masked, m, r, mode="ckpt", y_ids=y)
        out["loss"].backward()
        g = {n: p.grad for n, p in L.named_parameters()}
        rec = {"m": m, "rounds": r, "loss": round(float(out["loss"].detach()), 5),
               "unused_links": sorted({n.split(".")[0] for n, v in g.items() if v is None}),
               "all_grads_finite": all(bool(torch.isfinite(v).all()) for v in g.values() if v is not None),
               "grad_norm": {n: (round(float(v.norm()), 4) if torch.isfinite(v).all() else "nonfinite")
                             for n, v in g.items() if v is not None and n.endswith("weight")}}
        print(rec, flush=True); rows.append(rec)
        del L, out, g; torch.xpu.empty_cache()
    C.ledger("q3b-grad-health", {"determinism_cell": "m=12 r=2, links perturbed 0.01*randn drawn on CPU (seed 1)", "cells": CELLS,
                                 "mode": "ckpt", "links": "fresh identity per cell, no optimizer step", "item": it["id"], "scale": scale},
             {"determinism": determinism, "cells": rows}, seeds={"items": 0, "torch": 0, "perturbation": 1})


if __name__ == "__main__":
    C.guarded("q3b-grad-health", main)
