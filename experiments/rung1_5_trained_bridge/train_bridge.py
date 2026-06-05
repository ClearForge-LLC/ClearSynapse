#!/usr/bin/env python3
"""ClearSynapse Rung 1.5 -- TRAINED readout (the ClearAxon mechanism proof).

Question Rung-1 left open: does a TRAINED readout beat the zero-train one? Freeze
the model; train a small residual-MLP bridge that maps the sender's final latent
state h into a soft input-embedding for the SAME model, so the model emits the
gold answer. This is a MECHANISM proof, not a perf result: if a trained bridge
lifts accuracy above the zero-train no-cue floor on a tiny model on CPU, the
ClearAxon bet is sound and the GPU is just for scale. If it cannot, the approach
is suspect -- and we learned that for free.

Objectives:
  ce      : teacher-forced cross-entropy through the frozen model (meaningful).
  regress : MSE(bridge(h), mean gold-token embedding) -- no model fwd in train (cheap).
Eval (both): inject bridge(h), greedy-decode, last-number match -> trained-B acc,
to be read against the recorded zero-train B for the same model/corpus."""
import argparse, json, os, sys, time, random
import torch, torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data"))
from scoring import score_answer

class Bridge(nn.Module):
    def __init__(self, d, hidden=None):
        super().__init__()
        hidden = hidden or d
        self.w1 = nn.Linear(d, hidden); self.act = nn.GELU(); self.w2 = nn.Linear(hidden, d)
        nn.init.zeros_(self.w2.weight); nn.init.zeros_(self.w2.bias)  # start near identity (residual)
    def forward(self, h):
        return h + self.w2(self.act(self.w1(h)))

@torch.no_grad()
def decode_from_soft(model, emb, soft, max_ans, eos):
    ids = []; cur = soft; past = None
    for _ in range(max_ans):
        out = model(inputs_embeds=cur, past_key_values=past, use_cache=True); past = out.past_key_values
        nxt = int(out.logits[:, -1, :].argmax(-1))
        if eos is not None and nxt == eos: break
        ids.append(nxt); cur = emb(torch.tensor([[nxt]]))
    return ids

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--model", default="gpt2")  # MUST match the cache's model
    ap.add_argument("--objective", choices=["ce", "regress"], default="ce")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--bridge-hidden", type=int, default=0)  # 0 -> = hidden_size
    ap.add_argument("--val-frac", type=float, default=0.2)
    ap.add_argument("--max-ans", type=int, default=16)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    torch.set_num_threads(args.threads); torch.manual_seed(0); random.seed(0)

    blob = torch.load(args.cache); rows = blob["rows"]
    if args.limit: rows = rows[:args.limit]
    H = rows[0]["h"].numel()
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32).eval()
    for p in model.parameters(): p.requires_grad_(False)  # frozen receiver
    emb = model.get_input_embeddings(); eos = tok.eos_token_id

    random.shuffle(rows); nval = max(1, int(len(rows) * args.val_frac))
    val, train = rows[:nval], rows[nval:]
    bridge = Bridge(H, args.bridge_hidden or None)
    opt = torch.optim.Adam(bridge.parameters(), lr=args.lr)

    # precompute gold token ids (leading space for BPE) and regress targets
    for r in train + val:
        r["gold_ids"] = tok(" " + r["gold"], return_tensors="pt").input_ids  # [1,L]
        if args.objective == "regress":
            with torch.no_grad():
                r["tgt"] = emb(r["gold_ids"]).mean(1).float()  # [1,H]

    t0 = time.perf_counter()
    for ep in range(args.epochs):
        bridge.train(); random.shuffle(train); tot = 0.0
        for r in train:
            h = r["h"].float().view(1, 1, H)
            soft = bridge(h)
            if args.objective == "regress":
                loss = ((soft.view(1, H) - r["tgt"]) ** 2).mean()
            else:
                gold = r["gold_ids"]
                inp = torch.cat([soft, emb(gold[:, :-1])], dim=1) if gold.shape[1] > 1 else soft
                logits = model(inputs_embeds=inp).logits  # [1,L,V]
                loss = nn.functional.cross_entropy(logits.view(-1, logits.size(-1)), gold.view(-1))
            opt.zero_grad(); loss.backward(); opt.step(); tot += float(loss)
        # eval
        bridge.eval(); cor = 0
        with torch.no_grad():
            for r in val:
                soft = bridge(r["h"].float().view(1, 1, H))
                ids = decode_from_soft(model, emb, soft, args.max_ans, eos)
                cor += int(score_answer(tok.decode(ids), r["gold"]))
        print(f"[ep {ep+1}/{args.epochs}] train_loss={tot/max(1,len(train)):.4f} "
              f"val_trained_B_acc={cor/len(val):.3f} ({cor}/{len(val)}) {time.perf_counter()-t0:.0f}s", flush=True)

    s = {"model": args.model, "objective": args.objective, "n_train": len(train), "n_val": len(val),
         "epochs": args.epochs, "hidden_size": H, "val_trained_B_acc": round(cor / len(val), 3),
         "note": "compare to recorded zero-train no-cue B for same model/corpus; this is a mechanism proof"}
    print("\n=== SUMMARY ==="); print(json.dumps(s, indent=2))
    out = args.out or f"results_bridge_{args.objective}.json"
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    json.dump(s, open(out, "w"), indent=2)
    torch.save(bridge.state_dict(), out.replace(".json", ".pt"))
    print(f"[saved] {out}")

if __name__ == "__main__":
    main()
