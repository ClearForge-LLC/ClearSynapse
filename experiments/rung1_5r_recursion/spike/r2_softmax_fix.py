"""SYN-WO-1000 spike round 2, step 1 (§10.1): workaround candidates for the XPU fp32 softmax backward bug, checked
against CPU fp32 at the lengths the episode uses (257..600, 64 rows each): (a) softmax decomposed into exp / sum
(its backward never calls the softmax backward kernel); (b) padding the row to 512 or 1024 with -inf keys."""
import torch
import common as C


def decomposed(x):
    e = (x - x.detach().amax(-1, keepdim=True)).exp()
    return e / e.sum(-1, keepdim=True)


def padded(x, to):
    n = x.shape[-1]
    if n >= to:
        return torch.softmax(x, -1)
    pad = torch.full((*x.shape[:-1], to - n), float("-inf"), device=x.device, dtype=x.dtype)
    return torch.softmax(torch.cat([x, pad], -1), -1)[..., :n]


def main():
    g = torch.Generator().manual_seed(11); worst = {}
    for n in range(257, 601):
        x0 = torch.randn(64, n, generator=g) * 3; up = torch.randn(64, n, generator=g)
        r = x0.clone().requires_grad_(True); torch.softmax(r, -1).backward(up)
        for name, f in (("builtin", lambda x: torch.softmax(x, -1)), ("decomposed", decomposed),
                        ("pad1024", lambda x: padded(x, 1024))):
            x = x0.to("xpu").requires_grad_(True); f(x).backward(up.to("xpu"))
            e = float((x.grad.cpu() - r.grad).abs().max() / r.grad.abs().max())
            worst[name] = max(worst.get(name, 0.0), e if e == e else float("inf"))
    print(worst, flush=True)
    C.ledger("r2-softmax-fix", {"device": "xpu", "dtype": "fp32", "sizes": "257..600", "rows": 64}, {"worst_rel_err": worst}, seeds={"torch_generator": 11})


if __name__ == "__main__":
    C.guarded("r2-softmax-fix", main)
