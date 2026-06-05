#!/usr/bin/env python3
"""ClearSynapse Rung-1 / Test A (v2) -- adds adaptive halting + soft-token grounding.

v1 left two questions open:
  (1) wall-clock favored A only because B used a FIXED latent budget while A early-stops.
  (2) B (raw hidden-state injection) scored 0.0 -- an untrained consumer cannot read raw latent.

v2 adds two ORTHOGONAL knobs to answer them:
  --halt {fixed,cosine,eos}
        fixed  = run --max-latent steps (v1 behavior)
        cosine = stop when consecutive hidden states converge (cos >= --cos-thr) for --patience steps
        eos    = stop when the model's own next-token argmax is EOS (needs logits)
  --handoff {raw,soft}
        raw  = feed the raw last-layer hidden state back (v1 behavior)
        soft = project hidden state through the vocab head, take the top-k EXPECTED embedding,
               feed THAT back. Re-legalizes the latent into embedding space so an untrained
               model can actually consume it. Costs one vocab projection/step (cannot use
               --skip-lm-head); that compute-for-consumability trade IS a finding.

v1-equivalent run: --halt fixed --handoff raw. Greedy/deterministic, CPU-friendly.
"""
import argparse, json, time, re, os, datetime
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

def get_decoder(model):
    fn = getattr(model, "get_decoder", None)
    if callable(fn):
        try:
            d = fn()
            if d is not None: return d
        except Exception: pass
    for a in ("model", "transformer"):
        d = getattr(model, a, None)
        if d is not None: return d
    return model

@torch.no_grad()
def embeds_from_text(tok, emb, text):
    return emb(tok(text, return_tensors="pt").input_ids)

@torch.no_grad()
def greedy_decode(model, emb, start_embeds, max_new, eos_id, past=None):
    ids, cur = [], start_embeds
    for _ in range(max_new):
        out = model(inputs_embeds=cur, past_key_values=past, use_cache=True)
        past = out.past_key_values
        nxt = int(out.logits[:, -1, :].argmax(-1))
        if eos_id is not None and nxt == eos_id: break
        ids.append(nxt); cur = emb(torch.tensor([[nxt]]))
    return ids, past

@torch.no_grad()
def soft_token_embed(logits_last, W_emb, topk, temp):
    v = logits_last / max(1e-6, temp)
    vals, idx = torch.topk(v, min(topk, v.shape[-1]), dim=-1)
    p = torch.softmax(vals, dim=-1)[0]
    e = W_emb[idx[0]]
    return (p.unsqueeze(-1) * e).sum(0).view(1, 1, -1)

@torch.no_grad()
def latent_loop(model, dec, W_emb, start_embeds, args, eos_id):
    need_logits = (args.handoff == "soft") or (args.halt == "eos")
    use_dec = args.skip_lm_head and not need_logits
    runner = dec if use_dec else model
    kw = {} if use_dec else {"output_hidden_states": True}
    out = runner(inputs_embeds=start_embeds, past_key_values=None, use_cache=True, **kw)
    past = out.past_key_values
    h = (out.last_hidden_state if use_dec else out.hidden_states[-1])[:, -1:, :]
    steps, stable = 1, 0
    while steps < args.max_latent:
        if args.halt == "eos" and int(out.logits[:, -1, :].argmax(-1)) == eos_id:
            break
        nxt = soft_token_embed(out.logits[:, -1, :], W_emb, args.soft_topk, args.soft_temp) if args.handoff == "soft" else h
        out = runner(inputs_embeds=nxt, past_key_values=past, use_cache=True, **kw)
        past = out.past_key_values
        h_new = (out.last_hidden_state if use_dec else out.hidden_states[-1])[:, -1:, :]
        steps += 1
        if args.halt == "cosine":
            cs = F.cosine_similarity(h_new.flatten(), h.flatten(), dim=0).item()
            stable = stable + 1 if cs >= args.cos_thr else 0
            h = h_new
            if stable >= args.patience: break
        else:
            h = h_new
    return past, steps

def correct(ans, ref):
    return re.search(r"(?<![\d.])" + re.escape(str(ref)) + r"(?![\d.])", ans or "") is not None

def cond_A(model, tok, emb, q, eos, max_think, max_ans):
    t0 = time.perf_counter()
    think_ids, _ = greedy_decode(model, emb, embeds_from_text(tok, emb, q + "\nThink step by step:"), max_think, eos)
    step2 = q + "\nReasoning:" + tok.decode(think_ids) + "\nFinal answer (just the value): "
    ans_ids, _ = greedy_decode(model, emb, embeds_from_text(tok, emb, step2), max_ans, eos)
    return {"decoded_tokens": len(think_ids) + len(ans_ids), "latent_steps": 0,
            "seconds": round(time.perf_counter() - t0, 3), "answer": tok.decode(ans_ids).strip()}

def cond_B(model, dec, tok, emb, W_emb, q, eos, args):
    t0 = time.perf_counter()
    past, steps = latent_loop(model, dec, W_emb, embeds_from_text(tok, emb, q + "\n"), args, eos)
    cue = embeds_from_text(tok, emb, "\nFinal answer (just the value): ")
    ans_ids, _ = greedy_decode(model, emb, cue, args.max_ans, eos, past=past)
    return {"decoded_tokens": len(ans_ids), "latent_steps": steps,
            "seconds": round(time.perf_counter() - t0, 3), "answer": tok.decode(ans_ids).strip()}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="ibm-granite/granite-3.3-2b-instruct")
    ap.add_argument("--tasks", default=os.path.join(os.path.dirname(__file__), "tasks.json"))
    ap.add_argument("--handoff", choices=["raw", "soft"], default="soft")
    ap.add_argument("--halt", choices=["fixed", "cosine", "eos"], default="cosine")
    ap.add_argument("--max-think", type=int, default=48)
    ap.add_argument("--max-latent", type=int, default=48)
    ap.add_argument("--max-ans", type=int, default=16)
    ap.add_argument("--cos-thr", type=float, default=0.95)
    ap.add_argument("--patience", type=int, default=2)
    ap.add_argument("--soft-topk", type=int, default=50)
    ap.add_argument("--soft-temp", type=float, default=1.0)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--skip-lm-head", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    torch.set_num_threads(args.threads); torch.manual_seed(0)
    print(f"[load] {args.model}  handoff={args.handoff} halt={args.halt}", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32).eval()
    emb = model.get_input_embeddings(); W_emb = emb.weight
    dec = get_decoder(model); eos = tok.eos_token_id

    tasks = json.load(open(args.tasks)); rows = []
    for i, t in enumerate(tasks):
        A = cond_A(model, tok, emb, t["q"], eos, args.max_think, args.max_ans)
        try:
            B = cond_B(model, dec, tok, emb, W_emb, t["q"], eos, args)
        except Exception as e:
            B = {"decoded_tokens": None, "latent_steps": None, "seconds": None, "answer": f"<error: {type(e).__name__}: {e}>"}
        A["correct"] = correct(A["answer"], t["a"]); B["correct"] = correct(B["answer"], t["a"])
        rows.append({"task": t["q"], "ref": t["a"], "A_nl": A, "B_latent": B})
        print(f"[{i+1}/{len(tasks)}] A:{A['decoded_tokens']}tok {A['seconds']}s ok={A['correct']} | "
              f"B:{B['decoded_tokens']}tok+{B['latent_steps']}lat {B['seconds']}s ok={B['correct']}", flush=True)

    def m(k, f):
        v = [r[k][f] for r in rows if r[k][f] is not None]; return round(sum(v)/len(v), 3) if v else None
    s = {"model": args.model,
         "config": {"handoff": args.handoff, "halt": args.halt, "max_think": args.max_think, "max_latent": args.max_latent,
                    "max_ans": args.max_ans, "cos_thr": args.cos_thr, "patience": args.patience,
                    "soft_topk": args.soft_topk, "soft_temp": args.soft_temp, "skip_lm_head": args.skip_lm_head},
         "A_nl": {"mean_decoded_tokens": m("A_nl","decoded_tokens"), "mean_seconds": m("A_nl","seconds"),
                  "accuracy": round(sum(r["A_nl"]["correct"] for r in rows)/len(rows), 3)},
         "B_latent": {"mean_decoded_tokens": m("B_latent","decoded_tokens"), "mean_latent_steps": m("B_latent","latent_steps"),
                      "mean_seconds": m("B_latent","seconds"),
                      "accuracy": round(sum(r["B_latent"]["correct"] for r in rows)/len(rows), 3)}}
    at, bt = s["A_nl"]["mean_decoded_tokens"], s["B_latent"]["mean_decoded_tokens"]
    asec, bsec = s["A_nl"]["mean_seconds"], s["B_latent"]["mean_seconds"]
    s["token_reduction_x"] = round(at/bt, 2) if at and bt else None
    s["speedup_x"] = round(asec/bsec, 2) if asec and bsec else None
    print("\n=== SUMMARY ==="); print(json.dumps(s, indent=2))
    tag = f"{args.handoff}_{args.halt}"
    out = args.out or os.path.join(os.path.dirname(__file__), "results",
          re.sub(r"[^A-Za-z0-9]+", "_", args.model) + f"__v2_{tag}__" + datetime.datetime.now().strftime("%Y%m%d_%H%M%S") + ".json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump({"summary": s, "rows": rows}, open(out, "w"), indent=2)
    print(f"[saved] {out}")

if __name__ == "__main__":
    main()
