#!/usr/bin/env python3
"""ClearSynapse Rung-1 / Test A (v3) -- adds a no-think DIRECT control condition.

PURPOSE: v2 showed soft-token B reaches accuracy parity with NL CoT (A) on easy
arithmetic. But if the model can answer those directly, "parity" only proves the
soft handoff PRESERVES competence -- not that latent reasoning does work. v3 adds:
  C (direct): answer immediately, NO thinking (no NL trace, no latent steps).
Then the informative quantities are the GAPS:
  reasoning_gain = A_acc - C_acc   (does explicit CoT help over answering directly?)
  latent_gain    = B_acc - C_acc   (does latent thinking help over answering directly?)
Run on an EASY set (expect A~=C, gap~0 => tasks too easy, parity uninformative) and a
HARD set (expect A>C => reasoning matters; then B vs C tells if latent reasons).

Conditions: A=NL CoT handoff, B=soft-token latent handoff (v2), C=direct/no-think.
Greedy/deterministic, CPU-friendly, model-agnostic via --model.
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

def cond_C(model, tok, emb, q, eos, max_ans):
    t0 = time.perf_counter()
    ids, _ = greedy_decode(model, emb, embeds_from_text(tok, emb, q + "\nFinal answer (just the value): "), max_ans, eos)
    return {"decoded_tokens": len(ids), "latent_steps": 0,
            "seconds": round(time.perf_counter() - t0, 3), "answer": tok.decode(ids).strip()}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="ibm-granite/granite-3.3-2b-instruct")
    ap.add_argument("--tasks", default=os.path.join(os.path.dirname(__file__), "tasks.json"))
    ap.add_argument("--handoff", choices=["raw", "soft"], default="soft")
    ap.add_argument("--halt", choices=["fixed", "cosine", "eos"], default="fixed")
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
    print(f"[load] {args.model}  handoff={args.handoff} halt={args.halt} tasks={os.path.basename(args.tasks)}", flush=True)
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
        C = cond_C(model, tok, emb, t["q"], eos, args.max_ans)
        A["correct"] = correct(A["answer"], t["a"]); B["correct"] = correct(B["answer"], t["a"]); C["correct"] = correct(C["answer"], t["a"])
        rows.append({"task": t["q"], "ref": t["a"], "A_nl": A, "B_latent": B, "C_direct": C})
        print(f"[{i+1}/{len(tasks)}] A={A['correct']}({A['seconds']}s) B={B['correct']}({B['latent_steps']}lat) C={C['correct']} | ref={t['a']}", flush=True)

    n = len(rows)
    acc = lambda k: round(sum(r[k]["correct"] for r in rows)/n, 3)
    a_acc, b_acc, c_acc = acc("A_nl"), acc("B_latent"), acc("C_direct")
    s = {"model": args.model, "tasks": os.path.basename(args.tasks),
         "config": {"handoff": args.handoff, "halt": args.halt, "max_latent": args.max_latent, "skip_lm_head": args.skip_lm_head},
         "A_nl_acc": a_acc, "B_latent_acc": b_acc, "C_direct_acc": c_acc,
         "reasoning_gain_A_minus_C": round(a_acc - c_acc, 3),
         "latent_gain_B_minus_C": round(b_acc - c_acc, 3)}
    rg = s["reasoning_gain_A_minus_C"]
    if rg <= 0.05:
        s["interpretation"] = "Tasks within direct-answer range (A~=C): parity is competence-preservation, NOT evidence of latent reasoning. Need harder tasks."
    elif s["latent_gain_B_minus_C"] >= 0.5 * rg:
        s["interpretation"] = "Reasoning matters (A>C) AND latent recovers a large share of it (B>C): evidence latent thinking does real work."
    else:
        s["interpretation"] = "Reasoning matters (A>C) but latent does NOT recover it (B~=C): soft handoff preserves competence but does not reason. Bridge/training likely needed."
    print("\n=== SUMMARY ==="); print(json.dumps(s, indent=2))
    out = args.out or os.path.join(os.path.dirname(__file__), "results",
          re.sub(r"[^A-Za-z0-9]+", "_", args.model) + f"__v3_{os.path.splitext(os.path.basename(args.tasks))[0]}__" + datetime.datetime.now().strftime("%Y%m%d_%H%M%S") + ".json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump({"summary": s, "rows": rows}, open(out, "w"), indent=2)
    print(f"[saved] {out}")

if __name__ == "__main__":
    main()
