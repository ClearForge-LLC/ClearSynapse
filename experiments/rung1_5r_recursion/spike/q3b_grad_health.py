"""SYN-WO-1000 spike Q3b: are the gradients of the end-to-end CE finite on the B70 (bf16 base, fp32 links)?

Q3's memory ramp carried one set of links across cells and its loss went NaN after the m=80, r=1 cell.
Here every cell starts from fresh identity links (no optimizer step), one item, and we record: loss, whether
every link gradient is finite, and the gradient norm per link weight. (An fp32 base does not fit beside the
resident service, so the fp32 comparison is not available on the B70.)
"""
import torch
import common as C
from rounds import Links, episode
from q3_memory import calib_scale

CELLS = [(12, 1), (40, 1), (80, 1), (12, 3), (40, 3), (80, 3)]


def main():
    dev = "xpu"
    free, total = torch.xpu.mem_get_info()
    tok, model = C.load(dev, "bf16")
    torch.xpu.set_per_process_memory_fraction((free - int(0.75 * 2**30)) / total)
    items = C.synth_items(0, 8); it = items[1]
    scale, _, _ = calib_scale(tok, model, items, dev)
    full = C.prefill_ids(tok, it["q"], "cot", dev); masked = C.prefill_ids(tok, C.mask_q(it["q"]), "cot", dev)
    y = tok(" " + it["gold"], return_tensors="pt", add_special_tokens=False).input_ids.to(dev)
    rows = []
    for m, r in CELLS:
        torch.manual_seed(0); links = Links(model.config.hidden_size, scale).to(dev)
        out = episode(model, links, full, masked, m, r, mode="ckpt", y_ids=y)
        out["loss"].backward()
        g = {n: p.grad for n, p in links.named_parameters()}
        rec = {"m": m, "rounds": r, "loss": round(float(out["loss"].detach()), 5),
               "all_grads_finite": all(bool(torch.isfinite(v).all()) for v in g.values()),
               "grad_norm": {n: (round(float(v.norm()), 4) if torch.isfinite(v).all() else "nonfinite") for n, v in g.items() if n.endswith("weight")}}
        print(rec, flush=True); rows.append(rec)
        del links, out, g; torch.xpu.empty_cache()
    C.ledger("q3b-grad-health", {"cells": CELLS, "mode": "ckpt", "links": "fresh identity per cell, no optimizer step", "item": it["id"], "scale": scale},
             {"cells": rows}, seeds={"items": 0, "torch": 0})


if __name__ == "__main__":
    C.guarded("q3b-grad-health", main)
