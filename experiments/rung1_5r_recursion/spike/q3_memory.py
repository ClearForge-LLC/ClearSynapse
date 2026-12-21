"""SYN-WO-1000 spike Q3: peak B70 memory for one training step (forward over all rounds, CE on the
answer, backward through the frozen base into the links, AdamW step), batch size 1.

Safety on the shared card: the allocator is capped at (free at start − MARGIN) with
set_per_process_memory_fraction, so an over-budget cell raises OOM inside this process instead of
pushing the driver into the resident service's share. Cells are ramped smallest first; a mode stops at
its first OOM and the rest are extrapolated.
Naive vs ckpt equivalence and B70 determinism are measured in q3b_grad_health.py.
"""
import argparse, gc
import torch
import common as C
from rounds import Links, episode

MARGIN_GIB = 0.75
RAMP = [(12, 1), (40, 1), (80, 1), (40, 2), (80, 2), (40, 3), (80, 3)]


def gib(x): return round(x / 2**30, 3)


def calib_scale(tok, model, items, dev):
    emb = model.get_input_embeddings().weight
    with torch.no_grad():
        hn = [float(model.model(input_ids=C.prefill_ids(tok, it["q"], "cot", dev)).last_hidden_state[0, -1].float().norm()) for it in items]
        en = float(emb.float().norm(dim=-1).mean())
    return en / (sum(hn) / len(hn)), en, sum(hn) / len(hn)


def step(model, links, opt, tok, it, m, rounds, mode, dev):
    full = C.prefill_ids(tok, it["q"], "cot", dev); masked = C.prefill_ids(tok, C.mask_q(it["q"]), "cot", dev)
    y = tok(" " + it["gold"], return_tensors="pt", add_special_tokens=False).input_ids.to(dev)
    torch.xpu.reset_peak_memory_stats(); free0 = torch.xpu.mem_get_info()[0]
    t0 = C.now(dev)
    out = episode(model, links, full, masked, m, rounds, mode=mode, y_ids=y)
    t1 = C.now(dev)
    out["loss"].backward()
    t2 = C.now(dev)
    opt.step(); opt.zero_grad(set_to_none=False)
    t3 = C.now(dev)
    return {"m": m, "rounds": rounds, "mode": mode, "loss": round(float(out["loss"]), 5),
            "peak_alloc_gib": gib(torch.xpu.max_memory_allocated()), "reserved_gib": gib(torch.xpu.memory_reserved()),
            "driver_free_drop_gib": gib(free0 - torch.xpu.mem_get_info()[0]),
            "fwd_s": round(t1 - t0, 2), "bwd_s": round(t2 - t1, 2), "opt_s": round(t3 - t2, 3),
            "receiver_len": out["receiver_len"], "sender_len": out["sender_len"], "hops": out["hops"]}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--modes", default="ckpt,naive"); o = ap.parse_args()
    dev = "xpu"
    free_start, total = torch.xpu.mem_get_info()
    tok, model = C.load(dev, "bf16")
    free_model, _ = torch.xpu.mem_get_info()
    model_alloc = torch.xpu.memory_allocated()
    cap = free_start - int(MARGIN_GIB * 2**30)
    torch.xpu.set_per_process_memory_fraction(cap / total)
    items = C.synth_items(0, 8)
    scale, en, hn = calib_scale(tok, model, items, dev)
    print(f"[mem] free_start={gib(free_start)} total={gib(total)} model_alloc={gib(model_alloc)} cap={gib(cap)} scale={scale:.5f} (|emb row| {en:.4f} / |h| {hn:.2f})", flush=True)
    res = {"free_start_gib": gib(free_start), "total_gib": gib(total), "model_alloc_gib": gib(model_alloc),
           "driver_drop_after_load_gib": gib(free_start - free_model), "process_cap_gib": gib(cap),
           "scale": scale, "mean_norm_emb_row": en, "mean_norm_h_last": hn, "cells": []}

    for mode in o.modes.split(","):
        torch.manual_seed(0); links = Links(model.config.hidden_size, scale).to(dev)
        opt = torch.optim.AdamW(links.parameters(), lr=5e-4)
        for m, r in RAMP:
            try:
                rec = step(model, links, opt, tok, items[1], m, r, mode, dev)
            except torch.OutOfMemoryError as e:
                rec = {"m": m, "rounds": r, "mode": mode, "oom": True, "peak_alloc_gib_at_oom": gib(torch.xpu.max_memory_allocated()), "error": str(e)[:200]}
                print(f"[cell] {rec}", flush=True); res["cells"].append(rec)
                gc.collect(); torch.xpu.empty_cache()
                break
            print(f"[cell] {rec}", flush=True); res["cells"].append(rec)
            gc.collect(); torch.xpu.empty_cache()
        res[f"links_params_{mode}"] = sum(p.numel() for p in links.parameters())
        del links, opt; gc.collect(); torch.xpu.empty_cache()
    C.ledger("q3-memory", {"ramp": RAMP, "modes": o.modes, "batch_size": 1, "dtype": "bf16 base, fp32 links + AdamW", "margin_gib": MARGIN_GIB,
                           "item": items[1]["id"]}, res, seeds={"items": 0, "torch": 0})


if __name__ == "__main__":
    C.guarded("q3-memory", main)
