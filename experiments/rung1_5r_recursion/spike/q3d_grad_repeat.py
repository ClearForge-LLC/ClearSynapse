"""SYN-WO-1000 spike Q3d: is the backward at (m, r) reproducible, and how close to overflow is it? (follows Q3b/Q3c, F-1)
Identity links, ckpt mode, one item; the same backward three times per cell on --device; per-link-weight gradient norm
(float64), NaN and inf counts. On cpu use --dtype fp32 for the discriminating fp32 run."""
import argparse
import torch
import common as C
from rounds import Links, episode
from q3_memory import MARGIN_GIB, calib_scale


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--device", default="xpu"); ap.add_argument("--dtype", default="bf16")
    ap.add_argument("--cells", default="12x1,40x3"); ap.add_argument("--repeats", type=int, default=3); a = ap.parse_args()
    dev = a.device
    if dev == "xpu":
        free, total = torch.xpu.mem_get_info()
    tok, model = C.load(dev, a.dtype)
    if dev == "xpu":
        torch.xpu.set_per_process_memory_fraction((free - int(MARGIN_GIB * 2**30)) / total)
    items = C.synth_items(0, 8); it = items[1]
    scale, _, _ = calib_scale(tok, model, items, dev)
    full = C.prefill_ids(tok, it["q"], "cot", dev); masked = C.prefill_ids(tok, C.mask_q(it["q"]), "cot", dev)
    y = tok(" " + it["gold"], return_tensors="pt", add_special_tokens=False).input_ids.to(dev)
    rows = []
    for cell in a.cells.split(","):
        m, r = map(int, cell.split("x"))
        for k in range(a.repeats):
            torch.manual_seed(0); L = Links(model.config.hidden_size, scale).to(dev)
            out = episode(model, L, full, masked, m, r, mode="ckpt", y_ids=y); out["loss"].backward()
            rec = {"m": m, "rounds": r, "repeat": k, "loss": float(out["loss"].detach()),
                   "grads": {n: {"norm": float(p.grad.double().norm()), "nan": int(torch.isnan(p.grad).sum()), "inf": int(torch.isinf(p.grad).sum()),
                                 "max_abs_finite": float(p.grad[torch.isfinite(p.grad)].abs().max()) if torch.isfinite(p.grad).any() else None}
                             for n, p in L.named_parameters() if p.grad is not None and n.endswith("weight")}}
            print({**{k2: v for k2, v in rec.items() if k2 != "grads"}, "r_in.w2": rec["grads"]["r_in.w2.weight"]}, flush=True)
            rows.append(rec)
            del L, out
            if dev == "xpu": torch.xpu.empty_cache()
    C.ledger("q3d-grad-repeat", {"device": dev, "dtype": a.dtype, "cells": a.cells, "repeats": a.repeats, "links": "identity", "mode": "ckpt",
                                 "item": it["id"], "scale": scale}, {"rows": rows}, seeds={"items": 0, "torch": 0})


if __name__ == "__main__":
    C.guarded("q3d-grad-repeat", main)
