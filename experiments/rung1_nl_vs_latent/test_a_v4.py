#!/usr/bin/env python3
"""ClearSynapse Rung-1 / Test A (v4) -- FAIR HARNESS (chat-templated prompting).

v3 floored because RAW prompting handicaps an INSTRUCT model (no chat template) ->
even A (NL CoT) failed simple algebra, so A was not a fair baseline. v4 builds the
prefill with the tokenizer chat template. All three conditions share the SAME
templated user turn + assistant generation prompt:
  A (NL CoT) : think in TEXT then answer (generate freely).
  B (latent) : think in LATENT (soft-token) steps, then read out the answer.
               readout modes: default = decode DIRECTLY from the last latent logits
               (no cue); --b-cue = re-anchor with an explicit "Final answer:" cue
               (as in v2/v3). The cue control isolates whether B's score is about
               latent reasoning or about the readout mechanism.
  C (direct) : answer immediately, no thinking.
Robust scoring = LAST number match. N/floor guard on the auto-interpretation.
--only-b skips A and C for fast B-only controls (A/C are unchanged across B variants).
Greedy/deterministic, CPU-friendly.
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
        enc = tok.apply_chat_template([{"role": "user", "content": content}], add_generation_prompt=True, return_tensors="pt")
        return enc["input_ids"] if hasattr(enc, "keys") else enc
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
    if args.b_cue:
        # cue-restored readout: re-anchor with an explicit answer cue (as in v2/v3).
        cue = emb(tok("\nFinal answer (just the value): ", return_tensors="pt").input_ids)
        ids, _ = greedy_from_embeds(model, emb, cue, args.max_ans, eos, past=past)
    else:
        # no-cue readout: generate the answer DIRECTLY from the last latent logits.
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
    ap.add_argument("--max-new", type=int, default=160)
    ap.add_argument("--max-latent", type=int, default=32)
    ap.add_argument("--max-ans", type=int, default=48)
    ap.add_argument("--cos-thr", type=float, default=0.95)
    ap.add_argument("--patience", type=int, default=2)
    ap.add_argument("--soft-topk", type=int, default=50)
    ap.add_argument("--soft-temp", type=float, default=1.0)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--skip-lm-head", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--b-cue", action="store_true")   # restore explicit answer cue for B (readout control)
    ap.add_argument("--only-b", action="store_true")  # skip A and C (fast B-only controls)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    torch.set_num_threads(args.threads); torch.manual_seed(0)
    tok = AutoTokenizer.from_pretrained(args.model)
    templated = bool(getattr(tok, "chat_template", None))
    print(f"[load] {args.model}  chat_template={templated}  tasks={os.path.basename(args.tasks)}  b_cue={args.b_cue} only_b={args.only_b}", flush=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32).eval()
    emb = model.get_input_embeddings(); W_emb = emb.weight
    dec = get_decoder(model); eos = tok.eos_token_id

    tasks = json.load(open(args.tasks))
    if args.limit: tasks = tasks[:args.limit]
    rows = []
    SKIP = lambda: {"out_tokens": None, "latent_steps": 0, "seconds": None, "answer": "", "correct": None}
    for i, t in enumerate(tasks):
        A = SKIP() if args.only_b else cond_A(model, emb, tok, t["q"], eos, args.max_new)
        try:
            B = cond_B(model, dec, emb, tok, W_emb, t["q"], eos, args)
        except Exception as e:
            B = {"out_tokens": None, "latent_steps": None, "seconds": None, "answer": f"<error: {type(e).__name__}: {e}>"}
        C = SKIP() if args.only_b else cond_C(model, emb, tok, t["q"], eos, args.max_ans)
        if not args.only_b:
            A["correct"] = correct(A["answer"], t["a"]); C["correct"] = correct(C["answer"], t["a"])
        B["correct"] = correct(B["answer"], t["a"])
        rows.append({"task": t["q"], "ref": t["a"], "A_nl": A, "B_latent": B, "C_direct": C})
        print(f"[{i+1}/{len(tasks)}] A={A['correct']} B={B['correct']}({B['latent_steps']}lat) C={C['correct']} | ref={t['a']} | B_ans={B['answer'][:48]!r}", flush=True)

    n = len(rows)
    def acc(k):
        vals = [r[k]["correct"] for r in rows if r[k]["correct"] is not None]
        return round(sum(vals)/len(vals), 3) if vals else None
    a, b, c = acc("A_nl"), acc("B_latent"), acc("C_direct")
    rg = round(a - c, 3) if (a is not None and c is not None) else None
    lg = round(b - c, 3) if (b is not None and c is not None) else None
    if a is None or c is None:
        interp = f"B-only control (b_cue={args.b_cue}): B_acc={b}. Compare to the recorded full-run A/C for this task set."
    elif n < 6 or a < 0.4 or rg < 0.2:
        interp = f"UNDERPOWERED/INCONCLUSIVE (n={n}, A={a}, C={c}, A-C={rg}). Not enough headroom to judge latent reasoning."
    elif lg >= 0.5 * rg:
        interp = f"Reasoning matters (A-C={rg}) AND latent recovers a large share (B-C={lg}): evidence latent thinking does real work."
    else:
        interp = f"Reasoning matters (A-C={rg}) but latent does NOT recover it (B-C={lg}): soft handoff preserves competence, does not reason."
    s = {"model": args.model, "tasks": os.path.basename(args.tasks), "chat_templated": templated, "n": n,
         "config": {"handoff": args.handoff, "halt": args.halt, "max_new": args.max_new, "max_latent": args.max_latent, "b_cue": args.b_cue, "only_b": args.only_b},
         "A_nl_acc": a, "B_latent_acc": b, "C_direct_acc": c,
         "reasoning_gain_A_minus_C": rg, "latent_gain_B_minus_C": lg, "interpretation": interp}
    print("\n=== SUMMARY ==="); print(json.dumps(s, indent=2))
    tag = "v4cue" if args.b_cue else "v4"
    out = args.out or os.path.join(os.path.dirname(__file__), "results",
          re.sub(r"[^A-Za-z0-9]+", "_", args.model) + f"__{tag}_{os.path.splitext(os.path.basename(args.tasks))[0]}__" + datetime.datetime.now().strftime("%Y%m%d_%H%M%S") + ".json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump({"summary": s, "rows": rows}, open(out, "w"), indent=2)
    print(f"[saved] {out}")

if __name__ == "__main__":
    main()
