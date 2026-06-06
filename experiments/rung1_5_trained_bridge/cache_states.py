#!/usr/bin/env python3
"""ClearSynapse data runway: cache sender latent states for bridge training.

CACHE LANE (this file) bakes a capable model's capability into vectors so the
TRAINING LANE (train_bridge.py) never needs the big model resident. For each
task: run the model in latent mode (chat-templated CoT prefill -> latent_loop),
save the final hidden state h ("the sender's thought"), the gold answer's first
input-embedding + token id, a top-k vocab shadow (audit anchor), and ONCE in
meta the output (LM) head -- so head-CE and regress can train fully base-free.

MODEL-AGNOSTIC. Capacity-over-fit by design: cache from the largest model we can
RUN (inference-only), even via VRAM/RAM offload, because caching needs no
gradients. Offload args (--device-map/--max-vram/--max-ram) are plumbed for GPU
time; the CPU default (fp32, no offload) runs now. NOTE: true GPU offload also
needs latent_loop's internal tensors placed on-device -- a small card-time pass,
flagged in rig-gameplan.md (do not assume offload is GPU-tested yet)."""
import argparse, json, os, sys, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "rung1_nl_vs_latent"))
from test_a_v4 import build_prefill, latent_loop, get_decoder  # single source of truth

DTYPES = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt2")
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--handoff", choices=["raw", "soft"], default="soft")
    ap.add_argument("--halt", choices=["fixed", "cosine", "eos"], default="fixed")
    ap.add_argument("--max-latent", type=int, default=32)
    ap.add_argument("--soft-topk", type=int, default=50)
    ap.add_argument("--soft-temp", type=float, default=1.0)
    ap.add_argument("--cos-thr", type=float, default=0.95)
    ap.add_argument("--patience", type=int, default=2)
    ap.add_argument("--skip-lm-head", action="store_true")
    ap.add_argument("--shadow-topk", type=int, default=10)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--dtype", choices=list(DTYPES), default="fp32")
    ap.add_argument("--device-map", default=None)          # e.g. "auto" -> accelerate VRAM/RAM offload (GPU time)
    ap.add_argument("--max-vram", default=None)            # e.g. "7GiB"
    ap.add_argument("--max-ram", default=None)             # e.g. "48GiB"
    ap.add_argument("--quant", choices=["none","dynamic-int8"], default="none")  # CPU dynamic int8 on nn.Linear
    ap.add_argument("--no-cache-head", action="store_true")  # skip storing the LM head (base-free lanes need it)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    torch.set_num_threads(args.threads); torch.manual_seed(0)
    tok = AutoTokenizer.from_pretrained(args.model)
    kw = {"dtype": DTYPES[args.dtype]}
    if args.device_map:
        kw["device_map"] = args.device_map
        mm = {}
        if args.max_vram: mm[0] = args.max_vram
        if args.max_ram: mm["cpu"] = args.max_ram
        if mm: kw["max_memory"] = mm
    model = AutoModelForCausalLM.from_pretrained(args.model, **kw).eval()
    if args.quant == "dynamic-int8":
        model = torch.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
        print("[quant] dynamic-int8 applied to nn.Linear")
    emb = model.get_input_embeddings(); W_emb = emb.weight
    emb_dev = W_emb.device
    dec = get_decoder(model); eos = tok.eos_token_id

    tasks = json.load(open(args.corpus))
    if args.limit: tasks = tasks[:args.limit]
    rows = []; t0 = time.perf_counter()
    for i, t in enumerate(tasks):
        with torch.no_grad():
            pre = emb(build_prefill(tok, t["q"], "cot").to(emb_dev))
            past, steps, last = latent_loop(model, dec, W_emb, pre, args, eos)
            h = last.hidden_states[-1][:, -1:, :].squeeze(0).squeeze(0).float().half().cpu()  # [H]
            lg = last.logits[:, -1, :]
            sp, si = torch.topk(torch.softmax(lg.float(), -1)[0], args.shadow_topk)
            gid = tok(" " + str(t["a"]), return_tensors="pt").input_ids.to(emb_dev)
            gfirst = int(gid[0, 0])
            gin = emb(gid[:, :1]).squeeze(0).squeeze(0).float().half().cpu()  # [H] first gold-token input emb
        rows.append({"id": t.get("id", str(i)), "q": t["q"], "gold": str(t["a"]), "difficulty": t.get("difficulty"),
                     "h": h, "gold_first_id": gfirst, "gold_in_emb": gin,
                     "shadow_ids": si.cpu().tolist(), "shadow_probs": sp.float().half().cpu().tolist(), "latent_steps": steps})
        if (i + 1) % 25 == 0 or i + 1 == len(tasks):
            print(f"[{i+1}/{len(tasks)}] {(time.perf_counter()-t0)/(i+1):.1f}s/task", flush=True)

    meta = {"model": args.model, "hidden_size": int(rows[0]["h"].numel()) if rows else None,
            "handoff": args.handoff, "halt": args.halt, "max_latent": args.max_latent, "n": len(rows),
            "head_w": None, "head_b": None, "vocab_size": None}
    if not args.no_cache_head:
        hm = model.get_output_embeddings()
        if hm is not None:
            meta["head_w"] = hm.weight.detach().float().half().cpu()
            b = getattr(hm, "bias", None)
            meta["head_b"] = b.detach().float().half().cpu() if b is not None else None
            meta["vocab_size"] = int(meta["head_w"].shape[0])
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    torch.save({"meta": meta, "rows": rows}, args.out)
    print(f"[saved] {args.out}  n={meta['n']} H={meta['hidden_size']} head={'yes' if meta['head_w'] is not None else 'no'}")

if __name__ == "__main__":
    main()
