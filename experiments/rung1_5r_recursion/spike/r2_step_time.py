"""SYN-WO-1000 spike round 2, step 3 (§10.3): step time and peak memory per Q3 cell, round 1's chunk lists (block 0)
against the consolidated K/V (--blocks), bf16 on the B70 beside the resident model. Fresh identity links per run and no
optimizer step (round 1's Q3 carried one set of links across steps and went NaN). One warm-up run is discarded."""
import argparse
import torch
import common as C
import xpu_attn  # noqa: F401 - registers "eager_decomposed"
from rounds import Links, episode
from q3_memory import MARGIN_GIB, calib_scale

CELLS = "12x1,40x1,80x1,40x2,80x2,40x3,80x3"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--cells", default=CELLS)
    ap.add_argument("--configs", default="sdpa:0,sdpa:16,eager_decomposed:16", help="attn:block, comma-separated")
    a = ap.parse_args(); dev = "xpu"
    free, total = torch.xpu.mem_get_info()
    tok, model = C.load(dev, "bf16")
    torch.xpu.set_per_process_memory_fraction((free - int(MARGIN_GIB * 2**30)) / total)
    items = C.synth_items(0, 8); it = items[1]
    scale, _, _ = calib_scale(tok, model, items, dev)
    full = C.prefill_ids(tok, it["q"], "cot", dev); masked = C.prefill_ids(tok, C.mask_q(it["q"]), "cot", dev)
    y = tok(" " + it["gold"], return_tensors="pt", add_special_tokens=False).input_ids.to(dev)

    def run(m, r, b, attn="sdpa"):
        model.set_attn_implementation(attn)
        torch.manual_seed(0); L = Links(model.config.hidden_size, scale).to(dev)
        torch.xpu.reset_peak_memory_stats()
        t0 = C.now(dev); out = episode(model, L, full, masked, m, r, mode="ckpt", y_ids=y, block=b)
        t1 = C.now(dev); out["loss"].backward(); t2 = C.now(dev)
        row = {"m": m, "rounds": r, "block": b, "attn": attn, "fwd_s": round(t1 - t0, 2), "bwd_s": round(t2 - t1, 2),
               "peak_alloc_gib": round(torch.xpu.max_memory_allocated() / 2**30, 2), "loss": float(out["loss"].detach()), "hops": out["hops"]}
        del L, out; torch.xpu.empty_cache()
        return row

    run(12, 1, 0)  # warm-up, discarded
    rows = []
    for cell in a.cells.split(","):
        m, r = map(int, cell.split("x"))
        for cfg in a.configs.split(","):
            attn, b = cfg.split(":")
            rows.append(run(m, r, int(b), attn)); print(rows[-1], flush=True)
    C.ledger("r2-step-time", {"device": dev, "dtype": "bf16", "mode": "ckpt", "links": "identity, fresh per run", "item": it["id"],
                              "cells": a.cells, "configs": a.configs, "scale": scale, "b70_free_gib_at_start": round(free / 2**30, 2)},
             {"rows": rows}, seeds={"items": 0, "torch": 0})


if __name__ == "__main__":
    C.guarded("r2-step-time", main)
