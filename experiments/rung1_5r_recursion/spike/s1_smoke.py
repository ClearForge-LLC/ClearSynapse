"""SYN-WO-1000: smoke test of the ROUND-SPEC §9 stabilizer, CPU only (architect, 2026-12-22). A few clipped AdamW steps
of end-to-end CE at cell (12, 1) in fp32 with eager_decomposed attention, from identity links (where §1 starts), must
stay finite. This is not training: a handful of steps on dev-free synthetic items (synth_items(0, 8)), nothing kept.
Usage: python s1_smoke.py [--steps 3 --accum 2]   (writes one ledger entry, config kind "training")."""
import argparse
import math

import torch

import common as C
import stabilizer as S
import xpu_attn  # noqa: F401 - registers "eager_decomposed"
from r2_stage0 import ATTN, BLOCK, OUT as S0
from rounds import Links, episode

CELL, LR = (12, 1), 5e-4  # ROUND-SPEC §5: AdamW at 5e-4


def smoke(steps=3, accum=2, ledger=True):
    torch.set_num_threads(16)
    tok, model = C.load("cpu", "fp32"); model.set_attn_implementation(ATTN)
    scale = torch.load(S0 / "cpu-t16.pt")["scale"]
    torch.manual_seed(0); L = Links(model.config.hidden_size, scale)  # identity: W2 = 0, W3 = I
    opt = torch.optim.AdamW(L.parameters(), lr=LR)
    items = C.synth_items(0, 8)
    config = {"kind": "training", "smoke": True, "cell": "12x1", "attn": ATTN, "dtype": "fp32", "device": "cpu", "threads": 16,
              "block": BLOCK, "optimizer": f"AdamW lr {LR}", "clip": S.CLIP, "steps": steps, "accum": accum,
              "items": [it["id"] for it in items[:steps * accum]], "links": "identity (W2 = 0, W3 = I)", "scale": scale}
    recs, status = [], "completed"
    try:
        for step in range(steps):
            for j in range(accum):
                it = items[step * accum + j]
                full = C.prefill_ids(tok, it["q"], "cot", "cpu"); masked = C.prefill_ids(tok, C.mask_q(it["q"]), "cot", "cpu")
                y = tok(" " + it["gold"], return_tensors="pt", add_special_tokens=False).input_ids
                hops = S.HopNorms()
                out = episode(model, L, full, masked, *CELL, mode="ckpt", cap=hops, y_ids=y, block=BLOCK)
                rec = S.backward(out["loss"], L, hops)
                recs.append({"step": step, "micro": j, "item": it["id"], **rec})
                print(step, j, round(rec["loss"], 4), f"{rec['grad_norm']:.3g}", flush=True)
            opt.step(); opt.zero_grad(set_to_none=True)
    except S.NonFiniteStop as e:  # recorded, never skipped
        recs.append({"step": step, "micro": j, **e.record}); status = "stopped-nonfinite"
    finite = all(bool(torch.isfinite(p).all()) for p in L.parameters())
    res = {"status": status, "steps": recs, "params_finite": finite,
           "link_drift_from_identity": {n: float(p.detach().double().norm()) for n, p in L.named_parameters() if ".w2." in n}}
    if ledger:
        C.ledger("s1-smoke", config, res, status=status)
    return res


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--steps", type=int, default=3); ap.add_argument("--accum", type=int, default=2)
    a = ap.parse_args()
    r = smoke(a.steps, a.accum)
    if r["status"] != "completed" or not r["params_finite"] or not all(math.isfinite(s["loss"]) for s in r["steps"]):
        raise SystemExit(2)


if __name__ == "__main__":
    C.guarded("s1-smoke", main)
