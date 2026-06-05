#!/usr/bin/env python3
"""ClearSynapse data runway: cache sender latent states for bridge training.
For each task: run the model in latent mode (chat-templated CoT prefill ->
latent_loop) and save the final hidden state h ("the sender's thought") plus a
top-k vocab shadow of the zero-train readout (the audit anchor) plus the gold
answer. MODEL-AGNOSTIC: same script fills the cache for gpt2 now (CPU) and the
locked model later (GPU). Reuses the Rung-1 v4 latent primitives verbatim."""
import argparse, json, os, sys, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "rung1_nl_vs_latent"))
from test_a_v4 import build_prefill, latent_loop, get_decoder  # single source of truth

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
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    torch.set_num_threads(args.threads); torch.manual_seed(0)
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32).eval()
    emb = model.get_input_embeddings(); W_emb = emb.weight
    dec = get_decoder(model); eos = tok.eos_token_id
    tasks = json.load(open(args.corpus))
    if args.limit: tasks = tasks[:args.limit]
    rows = []; t0 = time.perf_counter()
    for i, t in enumerate(tasks):
        with torch.no_grad():
            past, steps, last = latent_loop(model, dec, W_emb, emb(build_prefill(tok, t["q"], "cot")), args, eos)
            h = last.hidden_states[-1][:, -1:, :].squeeze(0).squeeze(0).half().cpu()  # [H]
            lg = last.logits[:, -1, :]
            sp, si = torch.topk(torch.softmax(lg, -1)[0], args.shadow_topk)
        rows.append({"id": t.get("id", str(i)), "q": t["q"], "gold": str(t["a"]),
                     "difficulty": t.get("difficulty"), "h": h,
                     "shadow_ids": si.cpu().tolist(), "shadow_probs": sp.half().cpu().tolist(),
                     "latent_steps": steps})
        if (i + 1) % 25 == 0 or i + 1 == len(tasks):
            print(f"[{i+1}/{len(tasks)}] {(time.perf_counter()-t0)/(i+1):.1f}s/task", flush=True)
    meta = {"model": args.model, "hidden_size": int(rows[0]["h"].numel()) if rows else None,
            "handoff": args.handoff, "halt": args.halt, "max_latent": args.max_latent, "n": len(rows)}
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    torch.save({"meta": meta, "rows": rows}, args.out)
    print(f"[saved] {args.out}  meta={meta}")

if __name__ == "__main__":
    main()
