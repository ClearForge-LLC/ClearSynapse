"""SYN-WO-1000 spike round 2, step 1 (§10.1): the root of the B70 gradient blow-up, swept. fp32 softmax backward on the
XPU over the last dimension, sizes 1..--max, rows (64 x size), against CPU fp32; bf16 for contrast. Records every size
whose relative error exceeds 1e-3 (fp32) or 5e-2 (bf16)."""
import argparse
import torch
import common as C


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--max", type=int, default=1100); a = ap.parse_args()
    g = torch.Generator().manual_seed(7); bad = {"fp32": [], "bf16": []}; worst = {"fp32": 0.0, "bf16": 0.0}
    for n in range(1, a.max + 1):
        x0 = torch.randn(64, n, generator=g) * 3; up = torch.randn(64, n, generator=g)
        r = x0.clone().requires_grad_(True); torch.softmax(r, -1).backward(up)
        for name, dt, tol in (("fp32", torch.float32, 1e-3), ("bf16", torch.bfloat16, 5e-2)):
            x = x0.to("xpu", dt).requires_grad_(True); torch.softmax(x, -1).backward(up.to("xpu", dt))
            e = float((x.grad.float().cpu() - r.grad).abs().max() / r.grad.abs().max().clamp_min(1e-30))
            worst[name] = max(worst[name], e)
            if e > tol:
                bad[name].append([n, round(e, 4)])
    for k in bad:
        print(k, "bad sizes:", len(bad[k]), "worst", worst[k], "first 40:", [s for s, _ in bad[k][:40]], flush=True)
    C.ledger("r2-softmax-sweep", {"device": "xpu", "rows": 64, "sizes": f"1..{a.max}", "tolerance": {"fp32": 1e-3, "bf16": 5e-2}},
             {"bad": bad, "worst": worst, "torch": torch.__version__}, seeds={"torch_generator": 7})


if __name__ == "__main__":
    C.guarded("r2-softmax-sweep", main)
