#!/usr/bin/env python3
"""ClearSynapse Rung-1 / Test A (v4) -- FAIR HARNESS (chat-templated prompting).

WHY: v3's control floored (A=B=0.125, C=0.0) because the rig used RAW prompting,
but Granite-3.3-2b is an INSTRUCT model -> raw-prompted it behaves like a weak base
completer and even A (NL CoT) failed simple algebra. So A was not a fair NL baseline
and the does-latent-reason question was unanswerable. v4 fixes the harness:

  * If the tokenizer has a chat_template, build the prefill with apply_chat_template
    (instruct-correct). Raw fallback kept for base models (gpt2).
  * FAIR parallel across conditions from the SAME templated user turn + assistant
    generation prompt:
      A (NL CoT)  : think in TEXT then answer (generate freely).
      B (latent)  : think in LATENT steps (soft-token handoff), then generate the
                    answer directly -- NO "Final answer:" cue (A gets none either).
      C (direct)  : answer immediately, no thinking.
  * Robust correctness: compare the LAST number in the output to the reference
    (was a brittle lookaround regex that rejected trailing periods).
  * N/floor GUARD on the auto-interpretation (v3's heuristic misfired on noise).

Greedy/deterministic, CPU-friendly. Reasoning gains: A-C and B-C.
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

def last_number(text):
    nums = re.findall(r"-?\d+(?:\.\d+)?", text or "")
    return nums[-1] if nums else None

def correct(ans, ref):
    ln = last_number(ans)
    if ln is None: return False
    try: return abs(float(ln) - float(ref)) < 1e-6
    except Exception: return str(ln) == str(ref)

def build_prefill(tok, q, mode):
    """mode: 'cot' (A,B) or 'direct' (C). Returns token-id tensor [1,seq]."""
    if getattr(tok, "chat_template", None):
        content = (q + "\nThink step by step, then state the final numeric answer."
                   if mode == "cot" else
                   q + "\nReply with only the final number, no explanation.")
        enc = tok.apply_chat_template([{"role": "user", "content": content}], add_generation_prompt=True, return_tensors="pt"); return enc["input_ids"] if hasattr(enc, "keys") else enc
    suffix = "\nThink step by step:" if mode == "cot" else "\nFinal answer (just the value): "
    return tok(q + suffix, return_tensors="pt").input_ids

@torch.no_grad()
def greedy_from_embeds(model, emb, start_embeds, max_new, eos_id, past=None):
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
    """soft-token latent handoff. Returns (past, steps, last_out)."""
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
            stable = stable + 1 if cs >= args.cos_thr else 0; h = h_new
            if stable >= args.patience: break
        else:
            h = h_new
    return past, steps, out

def cond_A(model, emb, tok, q, eos, max_new):
    t0 = time.perf_counter()
    ids, _ = greedy_from_embeds(model, emb, emb(build_prefill(tok, q, "cot")), max_new, eos)
    return {"out_tokens": len(ids), "latent_steps": 0, "seconds": round(time.perf_counter()-t0, 3), "answer": tok.decode(ids).strip()}

@torch.no_grad()
def cond_B(model, dec, emb, tok, W_emb, q, eos, args):
    t0 = time.perf_counter()
    past, steps, last_out = latent_loop(model, dec, W_emb, emb(build_prefill(tok, q, "cot")), args, eos)
    # think in latent, then generate the answer DIRECTLY from the last latent logits (no cue).
    ids = []; nxt = int(last_out.logits[:, -1, :].argmax(-1)); cur_past = past
    for _ in range(args.max_ans):
        if eos is not None and nxt == eos: break
        ids.append(nxt)
        out = model(inputs_embeds=emb(torch.tensor([[nxt]])), past_key_values=cur_past, use_cache=True)
        cur_past = out.past_key_values; nxt = int(out.logits[:, -1, :].argmax(-1))
    return {"out_tokens": len(ids), "latent_steps": steps, "seconds": round(time.perf_counter()-t0, 3), "answer": tok.decode(ids).strip()}

def cond_C(model, emb, tok, q, eos, max_ans):
    t0 = time.perf_counter()
    ids, _ = greedy_from_embeds(model, emb, emb(build_prefill(tok, q, "direct")), max_ans, eos)
    return {"out_tokens": len(ids), "latent_steps": 0, "seconds": round(time.perf_counter()-t0, 3), "answer": tok.decode(ids).strip()}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="ibm-granite/granite-3.3-2b-instruct")
    ap.add_argument("--tasks", default=os.path.join(os.path.dirname(__file__), "tasks_hard.json"))
    ap.add_argument("--handoff", choices=["raw", "soft"], default="soft")
    ap.add_argument("--halt", choices=["fixed", "cosine", "eos"], default="fixed")
    ap.add_argument("--max-new", type=int, default=160)   # A: room to reason in text
    ap.add_argument("--max-latent", type=int, default=32)  # B: latent thinking steps
    ap.add_argument("--max-ans", type=int, default=48)     # B/C: answer decode budget
    ap.add_argument("--cos-thr", type=float, default=0.95)
    ap.add_argument("--patience", type=int, default=2)
    ap.add_argument("--soft-topk", type=int, default=50)
    ap.add_argument("--soft-temp", type=float, default=1.0)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--skip-lm-head", action="store_true")
    ap.add_argument("--limit", type=int, default=0)   # 0 = all tasks
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    torch.set_num_threads(args.threads); torch.manual_seed(0)
    tok = AutoTokenizer.from_pretrained(args.model)
    templated = bool(getattr(tok, "chat_template", None))
    print(f"[load] {args.model}  chat_template={templated}  tasks={os.path.basename(args.tasks)}", flush=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32).eval()
    emb = model.get_input_embeddings(); W_emb = emb.weight
    dec = get_decoder(model); eos = tok.eos_token_id

    tasks = json.load(open(args.tasks))
    if args.limit: tasks = tasks[:args.limit]
    rows = []
    for i, t in enumerate(tasks):
        A = cond_A(model, emb, tok, t["q"], eos, args.max_new)
        try:
            B = cond_B(model, dec, emb, tok, W_emb, t["q"], eos, args)
        except Exception as e:
            B = {"out_tokens": None, "latent_steps": None, "seconds": None, "answer": f"<error: {type(e).__name__}: {e}>"}
        C = cond_C(model, emb, tok, t["q"], eos, args.max_ans)
        A["correct"] = correct(A["answer"], t["a"]); B["correct"] = correct(B["answer"], t["a"]); C["correct"] = correct(C["answer"], t["a"])
        rows.append({"task": t["q"], "ref": t["a"], "A_nl": A, "B_latent": B, "C_direct": C})
        print(f"[{i+1}/{len(tasks)}] A={A['correct']}({A['out_tokens']}tok {A['seconds']}s) "
              f"B={B['correct']}({B['latent_steps']}lat) C={C['correct']} | ref={t['a']} | A_lastnum={last_number(A['answer'])}", flush=True)

    n = len(rows); acc = lambda k: round(sum(r[k]["correct"] for r in rows)/n, 3)
    a, b, c = acc("A_nl"), acc("B_latent"), acc("C_direct")
    rg, lg = round(a - c, 3), round(b - c, 3)
    # N/floor guard: do not interpret unless A clears a floor and shows a real gain.
    if n < 6 or a < 0.4 or rg < 0.2:
        interp = f"UNDERPOWERED/INCONCLUSIVE (n={n}, A={a}, C={c}, A-C={rg}). Not enough headroom to judge latent reasoning."
    elif lg >= 0.5 * rg:
        interp = f"Reasoning matters (A-C={rg}) AND latent recovers a large share (B-C={lg}): evidence latent thinking does real work."
    else:
        interp = f"Reasoning matters (A-C={rg}) but latent does NOT recover it (B-C={lg}): soft handoff preserves competence, does not reason."
    s = {"model": args.model, "tasks": os.path.basename(args.tasks), "chat_templated": templated, "n": n,
         "config": {"handoff": args.handoff, "halt": args.halt, "max_new": args.max_new, "max_latent": args.max_latent},
         "A_nl_acc": a, "B_latent_acc": b, "C_direct_acc": c,
         "reasoning_gain_A_minus_C": rg, "latent_gain_B_minus_C": lg, "interpretation": interp}
    print("\n=== SUMMARY ==="); print(json.dumps(s, indent=2))
    out = args.out or os.path.join(os.path.dirname(__file__), "results",
          re.sub(r"[^A-Za-z0-9]+", "_", args.model) + f"__v4_{os.path.splitext(os.path.basename(args.tasks))[0]}__" + datetime.datetime.now().strftime("%Y%m%d_%H%M%S") + ".json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump({"summary": s, "rows": rows}, open(out, "w"), indent=2)
    print(f"[saved] {out}")

if __name__ == "__main__":
    main()
