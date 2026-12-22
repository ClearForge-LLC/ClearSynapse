"""SYN-WO-1000 stage 0 follow-up (CPU-side diagnosis, beside the resident model, no window): how exact are the B70's fp32
kernels? Stage 0 found the B70's fp32 forward through (40, 3) far from CPU fp32 (loss 9.125 vs 10.484) while two CPU
thread counts agree to 2e-7. Each op here runs at Granite 2B shapes in fp32 on the xpu and on the CPU, against a float64
CPU reference: the relative L2 error says whether the op is computed at fp32 precision (~1e-7) or reduced (~1e-3 for
TF32-style). Small tensors only: no model load, a few hundred MiB on the card."""
import torch
import common as C

D, F, V, T = 2048, 8192, 49159, 512


def rel(x, ref):
    return float((x.double().cpu() - ref).norm() / ref.norm())


def main():
    g = torch.Generator().manual_seed(0)
    x = torch.randn(T, D, generator=g); w = torch.randn(F, D, generator=g) / D ** 0.5; wv = torch.randn(V, D, generator=g) / D ** 0.5
    q = torch.randn(32, T, 64, generator=g); k = torch.randn(32, T, 64, generator=g)
    ops = {
        "linear_2048x8192": (lambda d: torch.nn.functional.linear(x.to(d), w.to(d)), lambda: x.double() @ w.double().T),
        "linear_lm_head_49159": (lambda d: torch.nn.functional.linear(x.to(d), wv.to(d)), lambda: x.double() @ wv.double().T),
        "matmul_2d": (lambda d: x.to(d) @ w.to(d).T, lambda: x.double() @ w.double().T),
        "bmm_qkT": (lambda d: torch.bmm(q.to(d), k.to(d).transpose(1, 2)), lambda: torch.bmm(q.double(), k.double().transpose(1, 2))),
        "softmax_fwd": (lambda d: torch.softmax(x.to(d) * 3, -1), lambda: torch.softmax(x.double() * 3, -1)),
        "rms_norm": (lambda d: x.to(d) * torch.rsqrt(x.to(d).pow(2).mean(-1, keepdim=True) + 1e-5), lambda: x.double() * torch.rsqrt(x.double().pow(2).mean(-1, keepdim=True) + 1e-5)),
        "silu_mul": (lambda d: torch.nn.functional.silu(x.to(d)) * x.to(d), lambda: torch.nn.functional.silu(x.double()) * x.double()),
    }
    rows = []
    for name, (f, ref) in ops.items():
        r = ref()
        row = {"op": name, "cpu_fp32": rel(f("cpu"), r), "xpu_fp32": rel(f("xpu"), r)}
        rows.append(row); print(row, flush=True)
    settings = {"float32_matmul_precision": torch.get_float32_matmul_precision()}
    for path in ("torch.backends.mkldnn.matmul.fp32_precision", "torch.backends.mkldnn.fp32_precision", "torch.backends.fp32_precision"):
        try:
            settings[path] = eval(path)  # noqa: S307 - fixed attribute paths, read only
        except Exception as e:  # noqa: BLE001
            settings[path] = f"unavailable: {type(e).__name__}"
    print(settings, flush=True)
    C.ledger("r2-fp32-kernels", {"device": "xpu vs cpu", "dtype": "fp32", "reference": "cpu float64", "shapes": {"T": T, "D": D, "F": F, "V": V}},
             {"rows": rows, "settings": settings}, seeds={"torch_generator": 0})


if __name__ == "__main__":
    C.guarded("r2-fp32-kernels", main)
