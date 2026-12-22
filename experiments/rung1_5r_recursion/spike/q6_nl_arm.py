"""SYN-WO-1000 spike Q6: plain-language hand-off arm beside the masked floor and the full-context ceiling.

Same items, same model, same oracle, free-running greedy output (north-star invariant 1).
  floor    : receiver alone, masked question, CoT prefill, writes its answer.
  ceiling  : receiver with the full question (what the masked receiver lacks), CoT prefill.
  nl       : sender writes its reasoning as text from the full question; the masked receiver reads
             [masked question + the sender's text] and writes its answer.
Scoring: data/scoring.py, both modes; LAST number is primary for these CoT-style outputs (the answer comes
at the end), FIRST is reported beside it. Tokens = every decoded token of the arm (sender + receiver for nl).
Spike dev items: gen_synth seed 0, items [0, N). The build's committed dev split replaces this.
"""
import argparse, json
import torch
import common as C
from scoring import score_answer

MAX_NEW = 160


def receiver_ids(tok, masked_q, text, dev):
    content = (masked_q + "\n\nA teammate who can see the full problem wrote this reasoning:\n" + text.strip()
               + "\n\nThink step by step, then state the final numeric answer.")
    enc = C.pinned_prefill.pin(tok).apply_chat_template([{"role": "user", "content": content}], add_generation_prompt=True, return_tensors="pt")
    ids = enc["input_ids"] if hasattr(enc, "keys") else enc
    return ids.to(dev)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=200); o = ap.parse_args()
    dev = "xpu"
    tok, model = C.load(dev, "bf16"); emb = model.get_input_embeddings(); eos = tok.eos_token_id
    items = C.synth_items(0, o.n)

    def gen(ids):
        t0 = C.now(dev); out, _ = C.greedy(model, emb(ids), MAX_NEW, eos); return tok.decode(out, skip_special_tokens=True), len(out), C.now(dev) - t0

    arms = {a: {"first": [], "last": [], "tokens": [], "secs": [], "samples": []} for a in ("floor", "ceiling", "nl")}
    for i, it in enumerate(items):
        mq = C.mask_q(it["q"])
        rows = {}
        rows["floor"] = gen(C.prefill_ids(tok, mq, "cot", dev))
        rows["ceiling"] = gen(C.prefill_ids(tok, it["q"], "cot", dev))
        s_txt, s_n, s_t = gen(C.prefill_ids(tok, it["q"], "cot", dev))
        r_txt, r_n, r_t = gen(receiver_ids(tok, mq, s_txt, dev))
        rows["nl"] = (r_txt, s_n + r_n, s_t + r_t)
        for a, (txt, n, t) in rows.items():
            A = arms[a]
            A["first"].append(int(score_answer(txt, it["gold"], "first"))); A["last"].append(int(score_answer(txt, it["gold"], "last")))
            A["tokens"].append(n); A["secs"].append(t)
            if len(A["samples"]) < 10:
                A["samples"].append({"id": it["id"], "gold": it["gold"], "decode": txt[-160:], **({"sender_text": s_txt[:240]} if a == "nl" else {})})
        if (i + 1) % 20 == 0:
            print(f"[{i+1}/{len(items)}] " + " ".join(f"{a}: last={sum(v['last'])/(i+1):.3f} first={sum(v['first'])/(i+1):.3f}" for a, v in arms.items()), flush=True)

    n = len(items)

    def boot(a, b, key="last", B=2000):
        g = torch.Generator().manual_seed(0); x = torch.tensor(arms[a][key], dtype=torch.float); y = torch.tensor(arms[b][key], dtype=torch.float)
        idx = torch.randint(0, n, (B, n), generator=g); d = (x[idx] - y[idx]).mean(1)
        return [round(float(d.mean()), 4), round(float(d.quantile(0.025)), 4), round(float(d.quantile(0.975)), 4)]

    res = {a: {"acc_last": round(sum(v["last"]) / n, 4), "acc_first": round(sum(v["first"]) / n, 4),
               "mean_decoded_tokens": round(sum(v["tokens"]) / n, 1), "mean_wall_s": round(sum(v["secs"]) / n, 3),
               "total_wall_s": round(sum(v["secs"]), 1), "samples": v["samples"]} for a, v in arms.items()}
    res["paired_bootstrap_95"] = {"nl_minus_floor_last": boot("nl", "floor"), "ceiling_minus_floor_last": boot("ceiling", "floor"),
                                  "nl_minus_ceiling_last": boot("nl", "ceiling")}
    res["n"] = n
    res["per_item"] = {a: {"last": v["last"], "first": v["first"], "tokens": v["tokens"]} for a, v in arms.items()}
    print(json.dumps({a: {k: v for k, v in r.items() if k != "samples"} for a, r in res.items() if a in arms}, indent=1), flush=True)
    print(json.dumps(res["paired_bootstrap_95"]), flush=True)
    C.ledger("q6-nl-arm", {"n": n, "max_new": MAX_NEW, "split": "spike-dev: gen_synth seed 0 items [0,n)", "primary_scoring": "last",
                           "receiver_template": "masked q + teammate reasoning + CoT instruction (chat template)", "device": dev, "dtype": "bf16"},
             res, seeds={"items": 0, "bootstrap": 0})


if __name__ == "__main__":
    C.guarded("q6-nl-arm", main)
