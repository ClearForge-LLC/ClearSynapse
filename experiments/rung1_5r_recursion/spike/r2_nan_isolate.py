"""SYN-WO-1000 spike round 2, step 1 (§10.1): isolate the carried-state NaN on the B70 in bf16, beside the resident model.

Round 1 (Q3d): at (40, 3), identity links, ckpt mode, the first backward in a process is finite and every later one is NaN,
with a bitwise-identical forward. This runs one PLAN per process: a comma-separated list of actions, in order:
  bwd       a fresh identity Links, one episode, one backward; record loss, gradient finiteness and norms, and the
            backward-order index of the first latent hop whose gradient is non-finite (a hook on every hop tensor)
  bwd-anom  the same under torch.autograd.detect_anomaly(check_nan=True); records the anomaly message (names the op)
  opt       an AdamW step on the last Links, then a fresh optimizer (the "fresh optimizer state" probe)
  empty     gc.collect() + torch.xpu.synchronize() + torch.xpu.empty_cache()
  poison-nan / poison-zero
            allocate most of the free allocator memory as one tensor filled with NaN (or 0), then free it (kept in the
            caching allocator's pool). A kernel that reads memory it did not write then sees NaN (or 0).
Cell, item and seeds as round 1's Q3d. Ledger entry per process.
"""
import argparse
import gc
import torch
import common as C
import xpu_attn  # noqa: F401 - registers "eager_decomposed"
from rounds import Links, episode
from q3_memory import MARGIN_GIB, calib_scale


class HopGrads:
    """Capture-tap stand-in: registers a hook on every hop tensor; records the order in which hop gradients arrive."""
    def __init__(self): self.order = []
    def tap(self, t, *, hop_kind, round, step, sender_role, **kw):
        if t.requires_grad:
            tag = f"{hop_kind}:r{round}:s{step}:{sender_role}"
            t.register_hook(lambda g, tag=tag: self.order.append((tag, bool(torch.isfinite(g).all()), self._stats(g))))

    @staticmethod
    def _stats(g):
        f = torch.isfinite(g)
        return {"max_abs_finite": float(g[f].abs().max()) if f.any() else None, "inf": int(torch.isinf(g).sum()), "nan": int(torch.isnan(g).sum())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True); ap.add_argument("--cell", default="40x3"); ap.add_argument("--name", default="")
    ap.add_argument("--device", default="xpu"); ap.add_argument("--dtype", default="bf16"); ap.add_argument("--attn", default="")
    a = ap.parse_args()
    dev = a.device
    if dev == "xpu":
        free, total = torch.xpu.mem_get_info()  # before the model loads, as round 1
    tok, model = C.load(dev, a.dtype)
    if a.attn:  # e.g. "eager": the base's attention without the SDPA kernels
        model.set_attn_implementation(a.attn)
    if dev == "xpu":
        torch.xpu.set_per_process_memory_fraction((free - int(MARGIN_GIB * 2**30)) / total)
    items = C.synth_items(0, 8); it = items[1]
    scale, _, _ = calib_scale(tok, model, items, dev)
    full = C.prefill_ids(tok, it["q"], "cot", dev); masked = C.prefill_ids(tok, C.mask_q(it["q"]), "cot", dev)
    y = tok(" " + it["gold"], return_tensors="pt", add_special_tokens=False).input_ids.to(dev)
    m, r = map(int, a.cell.split("x"))
    steps, L = [], None
    for act in a.plan.split(","):
        rec = {"action": act}
        if act in ("bwd", "bwd-anom"):
            torch.manual_seed(0); L = Links(model.config.hidden_size, scale).to(dev)
            hg = HopGrads()
            try:
                with torch.autograd.detect_anomaly(check_nan=True) if act == "bwd-anom" else torch.enable_grad():
                    out = episode(model, L, full, masked, m, r, mode="ckpt", cap=hg, y_ids=y)
                    rec["loss"] = float(out["loss"].detach())
                    out["loss"].backward()
                rec["anomaly"] = None
            except RuntimeError as e:
                rec["anomaly"] = str(e)[:800]
            g = {n: p.grad for n, p in L.named_parameters() if p.grad is not None}
            rec["grads_finite"] = all(bool(torch.isfinite(t).all()) for t in g.values()) if g else None
            rec["r_in.w2_norm"] = float(g["r_in.w2.weight"].double().norm()) if "r_in.w2.weight" in g else None
            rec["nonfinite_params"] = sorted(n for n, t in g.items() if not torch.isfinite(t).all())
            bad = [i for i, (_, ok, _) in enumerate(hg.order) if not ok]
            rec["hop_grad_stats"] = [{"i": i, "hop": h, **st} for i, (h, _, st) in enumerate(hg.order)]
            rec["hop_grads_seen"] = len(hg.order)
            rec["first_nonfinite_hop"] = {"index_in_backward_order": bad[0], "hop": hg.order[bad[0]][0]} if bad else None
            del out
        elif act == "opt":
            opt = torch.optim.AdamW(L.parameters(), lr=1e-4)
            for p in L.parameters():
                if p.grad is not None:
                    p.grad.nan_to_num_(0.0)
            opt.step(); del opt
            rec["note"] = "AdamW step on the last Links (grads nan_to_num'd), optimizer then dropped"
        elif act == "empty":
            gc.collect(); torch.xpu.synchronize(); torch.xpu.empty_cache()
        elif act in ("poison-nan", "poison-zero"):
            f = torch.xpu.mem_get_info()[0]
            cap = int((free - int(MARGIN_GIB * 2**30)) - torch.xpu.memory_reserved())
            n = max(0, min(cap, f) - (256 << 20)) // 2
            t = torch.full((n,), float("nan") if act == "poison-nan" else 0.0, dtype=torch.bfloat16, device=dev)
            torch.xpu.synchronize(); rec["poison_gib"] = round(n * 2 / 2**30, 2); del t
        else:
            raise SystemExit(f"unknown action {act}")
        print(rec, flush=True)
        steps.append(rec)
    C.ledger("r2-nan-isolate" + (f"-{a.name}" if a.name else ""), {"plan": a.plan, "cell": a.cell, "links": "identity (fresh per bwd)",
             "mode": "ckpt", "dtype": a.dtype, "device": dev, "attn": model.config._attn_implementation, "item": it["id"], "scale": scale}, {"steps": steps}, seeds={"items": 0, "torch": 0})


if __name__ == "__main__":
    C.guarded("r2-nan-isolate", main)
