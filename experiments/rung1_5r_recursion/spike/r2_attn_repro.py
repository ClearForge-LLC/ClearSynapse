"""SYN-WO-1000 spike round 2, step 1 (§10.1): kernel-level reproduction candidate for the B70 bf16 gradient blow-up.
The episode's teacher-forced answer forward is a cached multi-token query (q_len 2 over ~331 positions, Granite's
32 query / 8 KV heads, head_dim 64, causal over the new tokens). This runs attention alone at those shapes on random
inputs, backward with a fixed random upstream gradient, and compares dq/dk/dv on --device/--dtype against CPU fp32:
SDPA with a boolean mask, SDPA with an additive finfo.min mask (as HF builds it), and eager attention (matmul+softmax).
Also the q_len=1 case (the latent steps), as control."""
import argparse
import torch
import torch.nn.functional as F
import common as C


def attn(q, k, v, kind, ql, ctx):
    T = ctx + ql
    allowed = torch.ones(ql, T, dtype=torch.bool, device=q.device).tril(ctx)
    if kind == "sdpa-bool":
        return F.scaled_dot_product_attention(q, k, v, attn_mask=allowed, enable_gqa=True)
    add = torch.zeros(ql, T, dtype=q.dtype, device=q.device).masked_fill(~allowed, torch.finfo(q.dtype).min)
    if kind == "sdpa-additive":
        return F.scaled_dot_product_attention(q, k, v, attn_mask=add, enable_gqa=True)
    if kind in ("sdpa-mha", "eager-mha"):  # K/V already expanded to 32 heads (leaves): no GQA in the graph
        if kind == "sdpa-mha":
            return F.scaled_dot_product_attention(q, k, v, attn_mask=allowed)
        kr, vr = k, v
    else:
        kr, vr = k.repeat_interleave(q.shape[1] // k.shape[1], 1), v.repeat_interleave(q.shape[1] // v.shape[1], 1)
    s = (q @ kr.transpose(-1, -2)) / q.shape[-1] ** 0.5 + add
    return torch.softmax(s.float(), -1).to(q.dtype) @ vr


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--device", default="xpu"); ap.add_argument("--dtype", default="bf16")
    ap.add_argument("--ctx", type=int, default=329); a = ap.parse_args()
    g = torch.Generator().manual_seed(0); rows = []
    for ql in (1, 2, 3):
        base = {n: torch.randn(*s, generator=g) * sc for n, s, sc in
                (("q", (1, 32, ql, 64), 3.0), ("k", (1, 8, a.ctx + ql, 64), 3.0), ("v", (1, 8, a.ctx + ql, 64), 1.0))}
        up = torch.randn(1, 32, ql, 64, generator=g)
        for kind in ("sdpa-bool", "sdpa-additive", "eager", "sdpa-mha", "eager-mha"):
            res = {}
            if kind.endswith("-mha"):
                base = {n: (x.repeat_interleave(4, 1) if n in "kv" and x.shape[1] == 8 else x) for n, x in base.items()}
            for dev, dt in ((a.device, C.DTYPES[a.dtype]), ("cpu", torch.float32)):
                t = {n: x.detach().clone().to(dev, dt).requires_grad_(True) for n, x in base.items()}
                o = attn(t["q"], t["k"], t["v"], kind, ql, a.ctx); o.backward(up.to(dev, o.dtype))
                res["ref" if (dev, dt) == ("cpu", torch.float32) else "test"] = {n: None if x.grad is None else x.grad.float().cpu() for n, x in t.items()}
            test = res["test"]
            row = {"q_len": ql, "kind": kind}
            for n in ("q", "k", "v"):
                ref = res["ref"][n]; d = test[n]
                if d is None:
                    row[f"d{n}_max"] = row[f"d{n}_rel_err"] = "no gradient"; continue
                row[f"d{n}_max"] = float(d.abs().max()) if torch.isfinite(d).all() else "non-finite"
                row[f"d{n}_ref_max"] = float(ref.abs().max())
                row[f"d{n}_rel_err"] = float((d - ref).abs().max() / ref.abs().max()) if torch.isfinite(d).all() else "non-finite"
            rows.append(row); print(row, flush=True)
    C.ledger("r2-attn-repro", {"device": a.device, "dtype": a.dtype, "ctx": a.ctx, "heads": "32 q / 8 kv, head_dim 64", "inputs": "randn*3 (q,k), randn (v)"},
             {"rows": rows}, seeds={"torch_generator": 0})




def ops_main():
    """--ops: the attention backward split into its ops, each alone, same shapes (q_len 2, 331 keys, 32 heads):
    bmm q@k^T, softmax (bf16 in, bf16 out), bmm p@v. Gradients vs CPU fp32."""
    ap = argparse.ArgumentParser(); ap.add_argument("--device", default="xpu"); ap.add_argument("--dtype", default="bf16")
    ap.add_argument("--ops", action="store_true"); a = ap.parse_args()
    g = torch.Generator().manual_seed(1); dt = C.DTYPES[a.dtype]; rows = []
    cases = {"bmm_qkT": (lambda x, y: x @ y.transpose(-1, -2), ((32, 2, 64), (32, 331, 64)), (32, 2, 331)),
             "softmax": (lambda x: torch.softmax(x, -1), ((32, 2, 331),), (32, 2, 331)),
             "bmm_pv": (lambda x, y: x @ y, ((32, 2, 331), (32, 331, 64)), (32, 2, 64)),
             "bmm_qkT_4d": (lambda x, y: x @ y.transpose(-1, -2), ((1, 32, 2, 64), (1, 32, 331, 64)), (1, 32, 2, 331)),
             "bmm_pv_4d": (lambda x, y: x @ y, ((1, 32, 2, 331), (1, 32, 331, 64)), (1, 32, 2, 64)),
             "softmax_logit_std9": (lambda x: torch.softmax(x * 3, -1), ((1, 32, 2, 331),), (1, 32, 2, 331)),
             "softmax_fp32_then_cast": (lambda x: torch.softmax(x.float() * 3, -1).to(x.dtype), ((1, 32, 2, 331),), (1, 32, 2, 331))}
    for name, (fn, shapes, oshape) in cases.items():
        ins = [torch.randn(*s, generator=g) * (3.0 if name != "bmm_pv" else 1.0) for s in shapes]
        if name.startswith("bmm_pv"):
            ins[0] = torch.softmax(ins[0] * 3, -1)
        up = torch.randn(*oshape, generator=g)
        grads = {}
        for dev, d in ((a.device, dt), ("cpu", torch.float32)):
            t = [x.detach().clone().to(dev, d).requires_grad_(True) for x in ins]
            fn(*t).backward(up.to(dev, d))
            grads[(dev, d)] = [x.grad.float().cpu() for x in t]
        for i, (gt, gr) in enumerate(zip(grads[(a.device, dt)], grads[("cpu", torch.float32)])):
            rows.append({"op": name, "input": i, "max": float(gt.abs().max()), "ref_max": float(gr.abs().max()),
                         "rel_err": float((gt - gr).abs().max() / gr.abs().max())})
            print(rows[-1], flush=True)
    C.ledger("r2-attn-ops", {"device": a.device, "dtype": a.dtype}, {"rows": rows}, seeds={"torch_generator": 1})


if __name__ == "__main__":
    import sys
    C.guarded("r2-attn-ops", ops_main) if "--ops" in sys.argv else C.guarded("r2-attn-repro", main)
