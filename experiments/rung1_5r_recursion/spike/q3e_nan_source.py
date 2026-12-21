"""SYN-WO-1000 spike Q3e: which backward op first produces the NaN at (40, 3)? (F-1)
Identity links, ckpt mode, one item, torch.autograd.detect_anomaly on the B70; records the anomaly message."""
import traceback
import torch
import common as C
from rounds import Links, episode
from q3_memory import MARGIN_GIB, calib_scale


def main():
    dev = "xpu"; free, total = torch.xpu.mem_get_info()
    tok, model = C.load(dev, "bf16")
    torch.xpu.set_per_process_memory_fraction((free - int(MARGIN_GIB * 2**30)) / total)
    items = C.synth_items(0, 8); it = items[1]
    scale, _, _ = calib_scale(tok, model, items, dev)
    full = C.prefill_ids(tok, it["q"], "cot", dev); masked = C.prefill_ids(tok, C.mask_q(it["q"]), "cot", dev)
    y = tok(" " + it["gold"], return_tensors="pt", add_special_tokens=False).input_ids.to(dev)
    torch.manual_seed(0); L = Links(model.config.hidden_size, scale).to(dev)
    res = {}
    try:
        with torch.autograd.detect_anomaly(check_nan=True):
            out = episode(model, L, full, masked, 40, 3, mode="ckpt", y_ids=y)
            res["loss"] = float(out["loss"].detach())
            out["loss"].backward()
        res["anomaly"] = None
        res["grads_finite"] = all(bool(torch.isfinite(p.grad).all()) for p in L.parameters() if p.grad is not None)
    except RuntimeError as e:
        res["anomaly"] = str(e)[:600]
        res["traceback_tail"] = traceback.format_exc()[-1500:]
    print(res, flush=True)
    C.ledger("q3e-nan-source", {"cell": "m=40 r=3", "mode": "ckpt", "links": "identity", "item": it["id"], "detect_anomaly": True}, res, seeds={"items": 0, "torch": 0})


if __name__ == "__main__":
    C.guarded("q3e-nan-source", main)
