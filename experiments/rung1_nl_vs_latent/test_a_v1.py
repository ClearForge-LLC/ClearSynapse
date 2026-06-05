#!/usr/bin/env python3
"""ClearSynapse Rung-1 / Test A (v1) -- NL handoff vs latent handoff.
Same model, no bridge, no training. See README for honest scope.
PRIMARY metric = decoded-token count. wall-clock captures A's re-encode tax.
Quality (cond B) is exploratory: the model was never trained to consume its
own hidden state, so raw latent injection may degrade -- that motivates Rung 2.
Greedy/deterministic, CPU-friendly, model-agnostic via --model.
"""
import argparse, json, time, re, os, datetime
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

def get_decoder(model):
    fn = getattr(model, "get_decoder", None)
    if callable(fn):
        try:
            d = fn()
            if d is not None: return d
        except Exception: pass
    for attr in ("model", "transformer"):
        d = getattr(model, attr, None)
        if d is not None: return d
    return model

@torch.no_grad()
def embeds_from_text(tok, emb, text):
    ids = tok(text, return_tensors="pt").input_ids
    return emb(ids)

@torch.no_grad()
def greedy_decode(model, emb, start_embeds, max_new, eos_id, past=None):
    ids, cur = [], start_embeds
    for _ in range(max_new):
        out = model(inputs_embeds=cur, past_key_values=past, use_cache=True)
        past = out.past_key_values
        nxt = int(out.logits[:, -1, :].argmax(-1))
        if eos_id is not None and nxt == eos_id:
            break
        ids.append(nxt)
        cur = emb(torch.tensor([[nxt]]))
    return ids, past

@torch.no_grad()
def latent_steps(model, dec, emb, start_embeds, k, skip_lm_head):
    runner = dec if skip_lm_head else model
    kw = {} if skip_lm_head else {"output_hidden_states": True}
    out = runner(inputs_embeds=start_embeds, past_key_values=None, use_cache=True, **kw)
    past = out.past_key_values
    h = (out.last_hidden_state if skip_lm_head else out.hidden_states[-1])[:, -1:, :]
    for _ in range(max(0, k - 1)):
        out = runner(inputs_embeds=h, past_key_values=past, use_cache=True, **kw)
        past = out.past_key_values
        h = (out.last_hidden_state if skip_lm_head else out.hidden_states[-1])[:, -1:, :]
    return past

def correct(ans, ref):
    return re.search(r"(?<![\d.])" + re.escape(str(ref)) + r"(?![\d.])", ans or "") is not None

def cond_A(model, tok, emb, q, eos, max_think, max_ans):
    t0 = time.perf_counter()
    think_ids, _ = greedy_decode(model, emb, embeds_from_text(tok, emb, q + "\nThink step by step:"), max_think, eos)
    step2 = q + "\nReasoning:" + tok.decode(think_ids) + "\nFinal answer (just the value): "
    ans_ids, _ = greedy_decode(model, emb, embeds_from_text(tok, emb, step2), max_ans, eos)
    return {"decoded_tokens": len(think_ids) + len(ans_ids), "latent_steps": 0,
            "seconds": round(time.perf_counter() - t0, 3), "answer": tok.decode(ans_ids).strip()}

def cond_B(model, dec, tok, emb, q, eos, n_latent, max_ans, skip):
    t0 = time.perf_counter()
    past = latent_steps(model, dec, emb, embeds_from_text(tok, emb, q + "\n"), n_latent, skip)
    cue = embeds_from_text(tok, emb, "\nFinal answer (just the value): ")
    ans_ids, _ = greedy_decode(model, emb, cue, max_ans, eos, past=past)
    return {"decoded_tokens": len(ans_ids), "latent_steps": n_latent,
            "seconds": round(time.perf_counter() - t0, 3), "answer": tok.decode(ans_ids).strip()}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="ibm-granite/granite-3.3-2b-instruct")
    ap.add_argument("--tasks", default=os.path.join(os.path.dirname(__file__), "tasks.json"))
    ap.add_argument("--max-think", type=int, default=48)
    ap.add_argument("--n-latent", type=int, default=48)
    ap.add_argument("--max-ans", type=int, default=16)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--skip-lm-head", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    torch.set_num_threads(args.threads); torch.manual_seed(0)
    print(f"[load] {args.model} ...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float32).eval()
    emb, dec, eos = model.get_input_embeddings(), get_decoder(model), tok.eos_token_id

    tasks = json.load(open(args.tasks)); rows = []
    for i, t in enumerate(tasks):
        A = cond_A(model, tok, emb, t["q"], eos, args.max_think, args.max_ans)
        try:
            B = cond_B(model, dec, tok, emb, t["q"], eos, args.n_latent, args.max_ans, args.skip_lm_head)
        except Exception as e:
            B = {"decoded_tokens": None, "latent_steps": args.n_latent, "seconds": None,
                 "answer": f"<error: {type(e).__name__}: {e}>"}
        A["correct"] = correct(A["answer"], t["a"])
        B["correct"] = correct(B["answer"], t["a"])
        rows.append({"task": t["q"], "ref": t["a"], "A_nl": A, "B_latent": B})
        print(f"[{i+1}/{len(tasks)}] A:{A['decoded_tokens']}tok {A['seconds']}s ok={A['correct']} | "
              f"B:{B['decoded_tokens']}tok+{B['latent_steps']}lat {B['seconds']}s ok={B['correct']}", flush=True)

    def m(k, f):
        v = [r[k][f] for r in rows if r[k][f] is not None]
        return round(sum(v)/len(v), 3) if v else None
    s = {"model": args.model,
         "params": {"max_think": args.max_think, "n_latent": args.n_latent, "max_ans": args.max_ans, "skip_lm_head": args.skip_lm_head},
         "A_nl": {"mean_decoded_tokens": m("A_nl","decoded_tokens"), "mean_seconds": m("A_nl","seconds"),
                  "accuracy": round(sum(r["A_nl"]["correct"] for r in rows)/len(rows), 3)},
         "B_latent": {"mean_decoded_tokens": m("B_latent","decoded_tokens"), "mean_latent_steps": args.n_latent,
                      "mean_seconds": m("B_latent","seconds"),
                      "accuracy": round(sum(r["B_latent"]["correct"] for r in rows)/len(rows), 3)}}
    at, bt = s["A_nl"]["mean_decoded_tokens"], s["B_latent"]["mean_decoded_tokens"]
    asec, bsec = s["A_nl"]["mean_seconds"], s["B_latent"]["mean_seconds"]
    s["token_reduction_x"] = round(at/bt, 2) if at and bt else None
    s["speedup_x"] = round(asec/bsec, 2) if asec and bsec else None
    print("\n=== SUMMARY ==="); print(json.dumps(s, indent=2))

    out = args.out or os.path.join(os.path.dirname(__file__), "results",
          re.sub(r"[^A-Za-z0-9]+", "_", args.model) + "__v1__" + datetime.datetime.now().strftime("%Y%m%d_%H%M%S") + ".json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump({"summary": s, "rows": rows}, open(out, "w"), indent=2)
    print(f"[saved] {out}")

if __name__ == "__main__":
    main()
