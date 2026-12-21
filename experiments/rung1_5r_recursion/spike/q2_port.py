"""SYN-WO-1000 spike Q2: port of the June seq_additive pilot to new code paths (device-aware, run dir
from the environment, capture on). Bug-for-bug faithful to
experiments/rung1_5_trained_bridge/seq_additive_pilot.py: same items (gen_synth seed 0, first 80),
same split (random.seed(0) shuffle), same M=12 soft-token sender rollout (soft_next uses head(h)
without Granite's logits_scaling, as June did), same non-identity Bridge init, same per-row CE on the
answer tokens appended after [masked prefill ; bridge(H)], Adam 1e-3, 8 epochs, MAXANS=8 first-int scoring.

Deliberate differences (each recorded in the ledger):
  * device/dtype selectable; on bf16 the bridge and Adam stay fp32 and its output is cast at the model boundary;
  * the bridge is initialised on CPU under torch.manual_seed(0) immediately before construction
    (June's init came from whatever the global RNG held after model load; not reproducible bit-for-bit);
  * items regenerated from gen_synth.one with seed 0 (June read ~/clearsynapse-run/synth_corpus.json from the
    Precision, not in git; item identity is by generator, not by file hash);
  * --receiver full: positive control through the identical path with the receiver's question unmasked;
  * every latent hop is captured (sender inner steps at cache time; bridged thoughts at each evaluation).
"""
import argparse, json, random, sys, time
import torch, torch.nn as nn, torch.nn.functional as F
import common as C
from clearsynapse import paths
from clearsynapse.capture import CaptureWriter, verify

LIMIT, EPOCHS, LR, M, TOPK, TEMP, VALFRAC, MAXANS = 80, 8, 1e-3, 12, 50, 1.0, 0.2, 8


class Bridge(nn.Module):  # June seq_additive's Bridge, verbatim (default nn.Linear init: NOT identity)
    def __init__(s, d):
        super().__init__(); s.w1 = nn.Linear(d, d); s.act = nn.GELU(); s.w2 = nn.Linear(d, d)

    def forward(s, x): return x + s.w2(s.act(s.w1(x)))


def adapter_sha(mod):
    return C.sha256_bytes(b"".join(p.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes() for p in mod.parameters()))


def main():
    try:
        _main()
    finally:  # a crash still seals what was captured, so verify can read it
        if CAP and not CAP[0]._closed:
            CAP[0].close()


CAP = []


def _main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default=paths.device()); ap.add_argument("--dtype", default="bf16")
    ap.add_argument("--receiver", choices=["masked", "full"], default="masked")
    ap.add_argument("--no-capture", action="store_true")
    o = ap.parse_args()
    dev = o.device
    torch.manual_seed(0); random.seed(0)
    tok, model = C.load(dev, o.dtype); eos = tok.eos_token_id
    emb = model.get_input_embeddings(); W = emb.weight; head = model.get_output_embeddings(); Hd = W.shape[1]
    W_cpu = head.weight.detach().float().cpu()

    def topk_fn(t):  # off the hot path, in the capture writer thread
        lg = (t.float().reshape(-1, Hd)[-1] @ W_cpu.T) / model.config.logits_scaling
        p, i = torch.softmax(lg, -1).topk(10)
        return [[tok.decode([int(k)]), round(float(v), 4)] for v, k in zip(p, i)]

    run_tag = f"q2-port-{o.receiver}-{dev}-{o.dtype}"
    run_id = f"{run_tag}-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}"
    cap = None if o.no_capture else CaptureWriter(
        paths.run_dir() / "capture", run_id, content_class="synthetic", model_id=paths.model_id(),
        model_revision=paths.model_revision(), adapter_id="june-seq-additive-bridge", topk_fn=topk_fn)
    if cap: CAP.append(cap)

    def soft_next(h):  # June: head(h) WITHOUT logits_scaling (=8) -> effective temperature 1/8
        lg = head(h)[0, -1]; v, idx = lg.topk(TOPK); w = torch.softmax(v / TEMP, -1)
        return (w.unsqueeze(-1) * W[idx]).sum(0).view(1, 1, -1)

    def latents(q, task_id):
        ids = C.prefill_ids(tok, q, "cot", dev)
        out = model(inputs_embeds=emb(ids), use_cache=True, output_hidden_states=True)
        past = out.past_key_values; h = out.hidden_states[-1][:, -1:, :]; seq = [h]
        for step in range(M - 1):
            if cap: cap.tap(h, task_id=task_id, split="dev", hop_kind="inner-step", round=0, step=step, layer=-1, sender_role="sender", receiver_role="sender")
            out = model(inputs_embeds=soft_next(h), past_key_values=past, use_cache=True, output_hidden_states=True)
            past = out.past_key_values; h = out.hidden_states[-1][:, -1:, :]; seq.append(h)
        if cap: cap.tap(h, task_id=task_id, split="dev", hop_kind="inner-step", round=0, step=M - 1, layer=-1, sender_role="sender", receiver_role="sender")
        return torch.cat(seq, 1)[0]

    items = C.synth_items(0, LIMIT)
    t0 = C.now(dev); cache = []
    hn, en = [], []
    with torch.no_grad():
        for i, t in enumerate(items):
            gid = tok(" " + t["gold"], return_tensors="pt", add_special_tokens=False).input_ids[0].to(dev)
            H = latents(t["q"], t["id"]).float()
            rq = C.mask_q(t["q"]) if o.receiver == "masked" else t["q"]
            me = emb(C.prefill_ids(tok, rq, "cot", dev))[0].detach()
            hn.append(float(H.norm(dim=-1).mean())); en.append(float(me.float().norm(dim=-1).mean()))
            cache.append({"H": H.detach(), "me": me, "gid": gid, "gold": t["gold"], "id": t["id"]})
    cache_s = C.now(dev) - t0
    print(f"[cache] {len(cache)} rows {cache_s:.1f}s  |H| mean {sum(hn)/len(hn):.2f}  |emb row| mean {sum(en)/len(en):.4f}", flush=True)
    random.shuffle(cache); nval = max(1, int(len(cache) * VALFRAC)); val = cache[:nval]; train = cache[nval:]
    print(f"[split] train={len(train)} val={len(val)} val_ids={[r['id'] for r in val]}", flush=True)

    def dec(prefix):
        ids, _ = C.greedy(model, prefix.unsqueeze(0), MAXANS, eos)
        return tok.decode(ids, skip_special_tokens=True)

    def hit(d, gold):
        fi = C.first_int(d); return int(fi is not None and fi == str(int(gold)))

    def eval_seq(bridge, tag):
        h = 0; samp = []; ash = adapter_sha(bridge) if cap else None
        with torch.no_grad():
            for r in val:
                b = bridge(r["H"])
                if cap: cap.tap(b, task_id=r["id"], split="dev", hop_kind="agent-handoff", round=0, step=-1, layer=-1, sender_role="sender", receiver_role="receiver", adapter_sha256=ash)
                d = dec(torch.cat([r["me"], b.to(r["me"].dtype)], 0)); h += hit(d, r["gold"])
                if len(samp) < 10: samp.append({"gold": r["gold"], "decode": d[:40]})
        return h / len(val), samp

    with torch.no_grad():
        floor_s = [dec(r["me"]) for r in val]
    mfloor = sum(hit(d, r["gold"]) for d, r in zip(floor_s, val)) / len(val)
    print(f"[{o.receiver}_floor] first-num={mfloor:.3f}  e.g. {floor_s[:3]}", flush=True)
    torch.manual_seed(0); bridge = Bridge(Hd).to(dev); opt = torch.optim.Adam(bridge.parameters(), lr=LR)
    a0, _ = eval_seq(bridge, "pre"); print(f"[seq+additive] pre-train first-num={a0:.3f}", flush=True)
    traj = []; t1 = C.now(dev)
    for ep in range(EPOCHS):
        random.shuffle(train); tot = 0.0
        for r in train:
            P = r["me"].shape[0]; a = r["gid"].shape[0]; L = P + r["H"].shape[0]
            prefix = torch.cat([r["me"], bridge(r["H"]).to(r["me"].dtype)], 0)
            inp = torch.cat([prefix, emb(r["gid"])], 0).unsqueeze(0)
            logits = model(inputs_embeds=inp, use_cache=False).logits[0]
            loss = F.cross_entropy(logits[L - 1:L - 1 + a].float(), r["gid"])
            opt.zero_grad(); loss.backward(); opt.step(); tot += float(loss)
        e = {"epoch": ep + 1, "ce": round(tot / len(train), 4)}
        if (ep + 1) % 4 == 0 or ep + 1 == EPOCHS:
            e["first_num"], _ = eval_seq(bridge, f"ep{ep+1}")
        traj.append(e); print(f"[ep {ep+1}] {e}", flush=True)
    train_s = C.now(dev) - t1
    acc, samples = eval_seq(bridge, "post")
    for s in samples: print(f"    gold={s['gold']:>4} :: {s['decode']!r}", flush=True)
    vrep = None
    if cap:
        cap.close(); vr = verify(paths.run_dir() / "capture", run_id)
        vrep = {"ok": vr.ok, "records_verified": vr.records_verified, "sealed": vr.sealed, "problems": vr.problems[:5], "seal_sha256": vr.seal_sha256}
        print(f"[verify] {vrep}", flush=True)
    res = {f"{o.receiver}_floor": round(mfloor, 3), "seq_additive_pre": round(a0, 3), "seq_additive_post": round(acc, 3),
           "transmit_gain": round(acc - mfloor, 3), "n_val": len(val), "n_train": len(train), "ce_trajectory": traj,
           "floor_samples": [{"gold": r["gold"], "decode": d[:40]} for d, r in zip(floor_s, val)][:10],
           "post_samples": samples, "mean_norm_H": round(sum(hn) / len(hn), 3), "mean_norm_receiver_emb_row": round(sum(en) / len(en), 5),
           "seconds": {"cache": round(cache_s, 1), "train": round(train_s, 1)},
           "adapter_sha256": adapter_sha(bridge), "capture_run_id": None if o.no_capture else run_id, "capture_verify": vrep,
           "june_cpu_fp32_reference": {"masked_floor": 0.0, "seq_additive_pre": 0.0, "seq_additive_post": 0.0, "transmit_gain": 0.0, "n_val": 16, "n_train": 64}}
    if dev.startswith("xpu"): res["xpu_peak_alloc_gib"] = round(torch.xpu.max_memory_allocated() / 2**30, 3)
    print(json.dumps({k: v for k, v in res.items() if not k.endswith("samples")}, indent=1), flush=True)
    C.ledger(run_tag, {"M": M, "EPOCHS": EPOCHS, "LR": LR, "LIMIT": LIMIT, "TOPK": TOPK, "TEMP": TEMP, "VALFRAC": VALFRAC, "MAXANS": MAXANS,
                       "device": dev, "dtype": o.dtype, "receiver": o.receiver, "adapter_dtype": "fp32", "optimizer": "Adam fp32",
                       "scoring": "first_int (June seq_additive)", "capture": not o.no_capture},
             res, seeds={"items": 0, "torch": 0, "python_random": 0, "bridge_init": "torch.manual_seed(0) on CPU before construction"})


if __name__ == "__main__":
    C.guarded("q2-port", main)
