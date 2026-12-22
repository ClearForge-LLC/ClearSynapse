"""SYN-WO-1000 spike round 2, step 2 (§10.2): the fp32 backward for the largest cell (m=80, r=3) on the B70.

fp32 weights (~9.4 GiB) do not fit beside the resident model (7.7 GiB free), so this one measurement runs inside a card
window (card_window.py: furnace777's evalrun.Card, the confirmed restore): Scotty's okay of 2026-12-22 01:38Z, for this
measurement only. It ran once, at 02:26Z (r2-fp32-window-20261222T022556603Z); the window plumbing has since moved into
card_window.py, shared with the stage 0 check.

Everything slow happens before the window: the fp32 model is loaded and the RMS scale calibrated on the CPU. Inside:
model to xpu, one episode at (80, 3) in ckpt mode, one backward, peak memory and times, model freed.
"""
import argparse
import time

import torch
import common as C
import xpu_attn  # noqa: F401 - registers "eager_decomposed" (the B70's fp32 softmax backward is broken)
from card_window import Window
from clearsynapse import paths
from clearsynapse.capture import CaptureWriter, verify
from rounds import Links, episode
from q3_memory import calib_scale


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--furnace", required=True, help="read-only export of furnace777 (for evalrun.Card)")
    ap.add_argument("--block", type=int, default=16); ap.add_argument("--deadline-min", type=float, default=12)
    ap.add_argument("--cell", default="80x3"); ap.add_argument("--attn", default="eager_decomposed")
    ap.add_argument("--rehearse", action="store_true", help="no window: bf16 beside the resident model, the same code otherwise")
    a = ap.parse_args(); m, r = map(int, a.cell.split("x")); dtype = "bf16" if a.rehearse else "fp32"
    config = dict(cell=a.cell, attn=a.attn, mode="ckpt", block=a.block, dtype=dtype, device="xpu", links="identity",
                  capture="on (training hops, F-9)", okay="Scotty, 2026-12-22 01:38Z, step 2 only")
    W = Window("r2-fp32-window", config, a.furnace, a.deadline_min, a.rehearse)
    # ---- before the window: everything slow --------------------------------------------------------------------------
    tok, model = C.load("cpu", dtype)
    model.set_attn_implementation(a.attn)
    items = C.synth_items(0, 8); it = items[1]
    scale, _, _ = calib_scale(tok, model, items, "cpu")
    full = C.prefill_ids(tok, it["q"], "cot", "cpu"); masked = C.prefill_ids(tok, C.mask_q(it["q"]), "cot", "cpu")
    y = tok(" " + it["gold"], return_tensors="pt", add_special_tokens=False).input_ids
    config.update(item=it["id"], scale=scale)
    rid = f"r2-fp32-window-m{m}-r{r}-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}"
    cap = CaptureWriter(paths.run_dir() / "capture", rid, content_class="synthetic", model_id=paths.model_id(),
                        model_revision=paths.model_revision(), adapter_id="identity-links", topk_fn=C.topk_shadow(tok, model))
    config["capture_run"] = rid

    def measure():
        t0 = time.time(); model.to("xpu"); torch.xpu.synchronize(); to_s = time.time() - t0
        torch.xpu.reset_peak_memory_stats(); free0 = torch.xpu.mem_get_info()[0]
        torch.manual_seed(0); L = Links(model.config.hidden_size, scale).to("xpu")
        t1 = C.now("xpu")
        out = episode(model, L, full.to("xpu"), masked.to("xpu"), m, r, mode="ckpt", cap=cap, task_id=it["id"], y_ids=y.to("xpu"), block=a.block)
        t2 = C.now("xpu"); out["loss"].backward(); t3 = C.now("xpu")
        g = L.r_in.w2.weight.grad
        W.res.update(measurement={
            "peak_alloc_gib": round(torch.xpu.max_memory_allocated() / 2**30, 2), "reserved_gib": round(torch.xpu.memory_reserved() / 2**30, 2),
            "driver_free_drop_gib": round((free0 - torch.xpu.mem_get_info()[0]) / 2**30, 2), "total_gib": round(torch.xpu.mem_get_info()[1] / 2**30, 2),
            "model_to_xpu_s": round(to_s, 1), "fwd_s": round(t2 - t1, 1), "bwd_s": round(t3 - t2, 1), "loss": float(out["loss"].detach()),
            "r_in.w2_grad_norm": float(g.double().norm()),
            "link_weight_grad_norms": {n: float(p.grad.double().norm()) for n, p in L.named_parameters() if p.grad is not None and n.endswith("weight")},
            "grads_finite": all(bool(torch.isfinite(p.grad).all()) for p in L.parameters() if p.grad is not None),
            "hops": out["hops"], "receiver_len": out["receiver_len"], "sender_len": out["sender_len"]})

    def finish():
        cap.close(); vr = verify(paths.run_dir() / "capture", rid)
        W.res["capture_verify"] = {"ok": vr.ok, "records_verified": vr.records_verified, "sealed": vr.sealed, "problems": vr.problems[:5], "seal_sha256": vr.seal_sha256}

    W.run(measure, release=lambda: model.to("cpu"), finish=finish)


if __name__ == "__main__":
    C.guarded("r2-fp32-window", main)
