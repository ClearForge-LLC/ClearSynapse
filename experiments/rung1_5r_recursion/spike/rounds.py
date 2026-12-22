"""SYN-WO-1000 spike: prototype of one Rung 1.5R episode (ROUND-SPEC.md), used to measure memory (Q3)
and capture (Q5). Spike-grade: the build half (§1) re-homes it after ratification.

Two roles share one frozen base model: the SENDER reads the full question, the RECEIVER the masked one.
Each role keeps its own append-only context (KV). A round:
  sender rolls out m latent thoughts  e_{t+1} = R_in(h_t)                    (inner link, Eq. 3)
  receiver context  += R_out_sr(H_sender)  (additive: appended, never replaced; Eq. 4, the ⊕ of §3.2)
  receiver rolls out m latent thoughts
  if more rounds: sender context += R_out_rs(H_receiver)  (loop closure, §3.2)
After the last round the receiver emits text (CE target during training, greedy decode at eval).

Two KV strategies, numerically the same computation:
  naive : one HF DynamicCache per role; autograd keeps every step's full K/V (quadratic memory);
  ckpt  : per-step K/V chunks kept in a list; every forward is wrapped in torch.utils.checkpoint and
          rebuilds the cache from the chunks, so backward recomputes one step at a time (linear memory).
          block=B > 0 (round 2, §10.3): every B steps a role's trailing per-step chunks are merged into one tensor
          (an autograd cat, so gradients still reach every step), so a step passes about n/B + B tensors per layer
          instead of n. A single growing tensor per prefix would be quadratic: each checkpointed step keeps its own
          input alive, and every step's input would be a fresh full-length copy. block=0 is round 1's chunk lists.
"""
import functools, math
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers import DynamicCache


class Residual(nn.Module):
    """R(x) = A x + W2 σ(W1 x). Inner link: A = I fixed (Eq. 3). Outer link: A = W3 trainable (Eq. 4).
    Identity at init: W2 = 0 (and W3 = I)."""

    def __init__(self, d, outer):
        super().__init__()
        self.w1, self.w2 = nn.Linear(d, d), nn.Linear(d, d)
        nn.init.zeros_(self.w2.weight); nn.init.zeros_(self.w2.bias)
        self.w3 = None
        if outer:
            self.w3 = nn.Linear(d, d, bias=False); nn.init.eye_(self.w3.weight)

    def forward(self, x):
        a = x if self.w3 is None else self.w3(x)
        return a + self.w2(F.gelu(self.w1(x)))


class Links(nn.Module):
    """fp32 adapters; cast at the model boundary. `scale` is a fixed (untrained) RMS match from the
    post-norm hidden-state space into the embedding-row space, computed once (ROUND-SPEC §4 choice C3)."""

    def __init__(self, d, scale=1.0):
        super().__init__()
        self.r_in, self.r_out_sr, self.r_out_rs = Residual(d, False), Residual(d, True), Residual(d, True)
        self.register_buffer("scale", torch.tensor(float(scale)))

    def inner(self, h): return self.r_in(h.float() * self.scale)
    def out_sr(self, H): return self.r_out_sr(H.float() * self.scale)
    def out_rs(self, H): return self.r_out_rs(H.float() * self.scale)


class Role:
    def __init__(self, name, model, mode, block=0):
        self.name, self.model, self.mode, self.block, self.loose = name, model, mode, block, 0
        self.L = model.config.num_hidden_layers
        self.cache = DynamicCache() if mode == "naive" else None
        self.k = [[] for _ in range(self.L)]; self.v = [[] for _ in range(self.L)]
        self.length = 0
        self.gate, self.latent = None, []  # B (architect ruling): the attention gate on this role's latent positions

    def gate_mask(self, T, dtype, device):
        """The additive mask for T new positions after self.length: causal, as HF's eager mask, plus log(gate) on every
        latent key position for every strictly later query (gate 0: that key is masked like a future one)."""
        P, lo = self.length, torch.finfo(dtype).min
        q = torch.arange(P, P + T, device=device)[:, None]; k = torch.arange(P + T, device=device)[None, :]
        lat = torch.tensor(self.latent, dtype=torch.bool, device=device)[None, :]
        m = torch.zeros(T, P + T, dtype=dtype, device=device).masked_fill(k > q, lo)
        bias = lo if self.gate == 0 else math.log(self.gate)
        return m.masked_fill(lat & (k < q), bias) if self.gate == 0 else m + (lat & (k < q)) * bias

    def _run(self, embeds, *chunks, mask=None):
        cache = DynamicCache()
        if chunks:
            n = len(chunks) // (2 * self.L)
            for l in range(self.L):
                ks = chunks[2 * l * n:(2 * l + 1) * n]; vs = chunks[(2 * l + 1) * n:(2 * l + 2) * n]
                cache.update(torch.cat(ks, -2), torch.cat(vs, -2), l)
        T = embeds.shape[1]
        h = self.model.model(inputs_embeds=embeds, past_key_values=cache, use_cache=True, attention_mask=mask).last_hidden_state
        new = []
        for l in range(self.L):  # clone: do not keep the full concatenated K/V alive through the view
            new += [cache.layers[l].keys[:, :, -T:].clone(), cache.layers[l].values[:, :, -T:].clone()]
        return (h, *new)

    def forward(self, embeds, latent=False):
        """Append `embeds` [1,T,D] to this role's context; return last-layer (post-norm) hidden states [1,T,D].
        latent: the new positions are latent (a hand-off or thoughts), which the gate, when set, scales."""
        T = embeds.shape[1]; self.latent += [latent] * T
        mask = None if self.gate is None else self.gate_mask(T, embeds.dtype, embeds.device)[None, None]
        if self.mode == "naive":
            h = self.model.model(inputs_embeds=embeds, past_key_values=self.cache, use_cache=True, attention_mask=mask).last_hidden_state
        else:
            n = len(self.k[0])
            flat = [t for l in range(self.L) for t in (*self.k[l], *self.v[l])] if n else []
            run = functools.partial(self._run, mask=mask)
            if torch.is_grad_enabled():
                out = checkpoint(run, embeds, *flat, use_reentrant=False)
            else:
                out = run(embeds, *flat)
            h = out[0]
            for l in range(self.L):
                self.k[l].append(out[1 + 2 * l]); self.v[l].append(out[2 + 2 * l])
            self.loose = self.loose + 1 if self.length else 0  # the prompt prefill is already one tensor
            if self.block and self.loose >= self.block:
                for l in range(self.L):
                    self.k[l][-self.loose:] = [torch.cat(self.k[l][-self.loose:], -2)]
                    self.v[l][-self.loose:] = [torch.cat(self.v[l][-self.loose:], -2)]
                self.loose = 0
        self.length += embeds.shape[1]
        return h


def episode(model, links, full_ids, masked_ids, m, rounds, mode="ckpt", cap=None, task_id="", split="dev",
            y_ids=None, decode_max=0, eos=None, block=0, gate=None):
    """One Rung 1.5R episode. Returns dict(loss, logits_last, decoded_ids, hops)."""
    emb, dtype = model.get_input_embeddings(), model.dtype
    S, R = Role("sender", model, mode, block), Role("receiver", model, mode, block)
    R.gate = gate  # B: None is today's episode; a value scales attention to the receiver's latent positions
    hops = 0

    def tap(t, kind, r, step, snd, rcv):
        nonlocal hops
        hops += 1
        if cap is not None:
            cap.tap(t, task_id=task_id, split=split, hop_kind=kind, round=r, step=step, layer=-1, sender_role=snd, receiver_role=rcv)

    def rollout(role, h, r):
        H = []
        for i in range(m):
            h = role.forward(links.inner(h).to(dtype), latent=True)[:, -1:]
            tap(h, "inner-step", r, i, role.name, role.name)
            H.append(h)
        return torch.cat(H, 1)

    hS = S.forward(emb(full_ids))[:, -1:]
    hR = R.forward(emb(masked_ids))[:, -1:]
    H_R = None
    for r in range(1, rounds + 1 if m > 0 else 1):  # m = 0: no thoughts, no hand-off (ROUND-SPEC §6)
        if r > 1:
            blk = links.out_rs(H_R); tap(blk, "round-handoff", r, -1, "receiver", "sender")
            hS = S.forward(blk.to(dtype), latent=True)[:, -1:]
        H_S = rollout(S, hS, r)
        blk = links.out_sr(H_S); tap(blk, "agent-handoff", r, -1, "sender", "receiver")
        hR = R.forward(blk.to(dtype), latent=True)[:, -1:]
        H_R = rollout(R, hR, r)
    h_last = H_R[:, -1:] if m > 0 else hR
    scale = model.config.logits_scaling
    out = {"hops": hops, "logits_last": (model.lm_head(h_last) / scale).float(), "loss": None, "decoded_ids": []}
    if y_ids is not None:  # teacher-forced CE on the answer tokens after the receiver's last thought
        hy = R.forward(emb(y_ids[:, :-1])) if y_ids.shape[1] > 1 else None
        hs = h_last if hy is None else torch.cat([h_last, hy], 1)
        logits = model.lm_head(hs) / scale
        out["loss"] = F.cross_entropy(logits[0].float(), y_ids[0])
    elif decode_max:
        with torch.no_grad():
            nxt = int(out["logits_last"][0, -1].argmax())
            for _ in range(decode_max):
                if eos is not None and nxt == eos:
                    break
                out["decoded_ids"].append(nxt)
                h = R.forward(emb(torch.tensor([[nxt]], device=full_ids.device)))[:, -1:]
                nxt = int((model.lm_head(h) / scale)[0, -1].argmax())
    out["receiver_len"], out["sender_len"] = R.length, S.length
    return out
