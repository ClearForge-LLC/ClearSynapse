"""Rung 1.5R training stabilizer (architect ruling on PR 6, 2026-12-22; ROUND-SPEC §9). Every §1 training episode
goes through `backward()`. It does three things:

1. **Hard stop.** On the first non-finite loss, link gradient or hop gradient it raises NonFiniteStop, which carries
   the record. The caller writes that record to its ledger with status "stopped-nonfinite" and stops. A non-finite step
   is never skipped and never zeroed.
2. **Per-hop gradient-norm log.** The L2 norm of the gradient at every latent hop, in arrival order, goes into the step
   record. `check_training_results` refuses a training ledger whose step records lack it (common.ledger calls it for
   config kind "training").
3. **Clipping.** Global L2-norm clipping of the link gradient to CLIP, per episode, before it is accumulated into
   p.grad. Per episode, not per optimizer step: the chaos is per episode (F-17), and one burst inside an accumulated
   batch of 4 would otherwise set that whole step's direction.

CLIP = 1.0 is far below every link-gradient norm measured on CPU in fp32 at the training cells. At identity (where
training starts) the global norm is 2.0e4-4.0e4 at (12, 1) and 1.8e5-2.3e5 at (40, 3) across B70-sized jitter seeds
(ledgers s0-redesign-20261222T090546098Z, ...091635748Z); 1e-3 off identity at (40, 3) it ran from 3e5 to 1e12.
So the clip is always active, and every episode adds a unit-norm gradient. The step size is then set by AdamW's
learning rate and moments, never by an episode's gradient magnitude, which is the part that one-ulp rounding changes by
up to 10^4x; the direction is what survives (FEEDBACK, Stage 0). Under AdamW this costs nothing at a steady norm,
because Adam is invariant to a constant gradient scale. A burst can no longer inflate the second moment for
thousands of steps. Clipping does not fix a direction that rounding flips; the redesign's measurement C is about that.
"""
import math

import torch

CLIP = 1.0


class NonFiniteStop(RuntimeError):
    """A hard stop: `record` is the step record (reason, loss, the non-finite parameters or hops, the hop log)."""

    def __init__(self, record):
        super().__init__(record["reason"])
        self.record = record


class HopNorms:
    """Capture tap for rounds.episode(cap=...): the gradient L2 norm at every latent hop, in the order the backward
    reaches them. Forwards every tap to `inner` (the capture tap), so the capture is unchanged."""

    def __init__(self, inner=None):
        self.inner, self.log = inner, []

    def tap(self, t, **kw):
        if self.inner is not None:
            self.inner.tap(t, **kw)
        if t.requires_grad:
            tag = f"{kw['hop_kind']}:r{kw['round']}:s{kw['step']}:{kw['sender_role']}"
            t.register_hook(lambda g, tag=tag: self.log.append(
                {"hop": tag, "norm": float(g.detach().double().norm()), "finite": bool(torch.isfinite(g).all())}))


def backward(loss, links, hops, clip=CLIP):
    """One episode's backward. Raises NonFiniteStop on any non-finite value. Otherwise it adds the episode's link
    gradient, clipped to global L2 norm `clip`, to p.grad, and returns the step record."""
    named = [(n, p) for n, p in links.named_parameters() if p.requires_grad]
    rec = {"loss": float(loss.detach()), "clip": clip, "hop_grad_norms": hops.log}  # the log fills during autograd.grad
    if not math.isfinite(rec["loss"]):
        raise NonFiniteStop({**rec, "reason": "non-finite loss"})
    grads = torch.autograd.grad(loss, [p for _, p in named], allow_unused=True)
    grads = [torch.zeros_like(p) if g is None else g for g, (_, p) in zip(grads, named)]
    bad_hops = [h["hop"] for h in hops.log if not h["finite"]]
    bad = [n for g, (n, _) in zip(grads, named) if not bool(torch.isfinite(g).all())]
    if bad or bad_hops:
        raise NonFiniteStop({**rec, "reason": "non-finite gradient", "params": bad, "hops": bad_hops})
    norm = math.sqrt(sum(float(g.double().norm()) ** 2 for g in grads))
    k = min(1.0, clip / norm) if norm > 0 else 1.0
    with torch.no_grad():
        for g, (_, p) in zip(grads, named):
            p.grad = g * k if p.grad is None else p.grad + g * k
    rec.update(grad_norm=norm, clip_factor=k, clipped=k < 1.0)
    hops.log = []  # one episode's log per record: a reused tap starts empty
    return rec


REQUIRED = ("hop_grad_norms", "grad_norm", "clip")


def check_training_results(results):
    """A training ledger's results must hold `steps`: a list of step records, each with the per-hop log, the norm
    before clipping and the clip. A hard stop is a step record with `reason` and the hop log."""
    steps = results.get("steps")
    if not isinstance(steps, list) or not steps:
        raise ValueError("training ledger without step records")
    for s in steps:
        need = ("hop_grad_norms", "reason") if "reason" in s else REQUIRED
        missing = [k for k in need if k not in s]
        if missing:
            raise ValueError(f"training step record lacks {missing}")
        if "reason" not in s and not s["hop_grad_norms"]:
            raise ValueError("a completed training step logged no hop gradient (every trained cell has m > 0)")
