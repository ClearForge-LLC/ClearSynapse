#!/usr/bin/env python3
"""ClearSynapse Rung 1.5 -- TRAINED readout (the ClearAxon mechanism proof).

Train a small residual-MLP bridge mapping the sender's final latent h into a soft
input-embedding so the SAME frozen model emits the gold answer. Mechanism proof:
if a trained bridge clears the zero-train no-cue floor, the ClearAxon bet is sound
and the GPU is just for scale.

OBJECTIVE LADDER (by what must be RESIDENT -- this is the unlock that lets a
capable/8B model train cheaply: cache once, then the base evaporates):
  regress  : MSE(bridge(h), gold first-token input-embedding).      BASE-FREE (cache only).
  head_ce  : CE(LM_head(bridge(h)), gold first-token id).            BASE-FREE (cache + cached head).
             The sweet spot -- a meaningful single-token readout with no base loaded.
  full_ce  : teacher-forced CE through the frozen base over the whole answer.
             BASE RESIDENT -> use --int8 (QLoRA-style: frozen int8 base + fp16 bridge,
             ~5-7GB, fits the A1000 at <=4B). 8B cannot be resident on 8GB -> use the
             base-free lanes for 8B.
EVAL:
  head    : argmax(LM_head(bridge(h))) == gold first id.             BASE-FREE.
  decode  : inject bridge(h), greedy-decode, last-number match.      BASE RESIDENT.
Read the eval accuracy against the recorded zero-train no-cue B for the same model."""
import argparse, json, os, sys, time, random
import torch, torch.nn as nn
from transformers import AutoTokenizer
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data"))
from scoring import score_answer

class Bridge(nn.Module):
    def __init__(self, d, hidden=None):
        super().__init__()
        hidden = hidden or d
        self.w1 = nn.Linear(d, hidden); self.act = nn.GELU(); self.w2 = nn.Linear(hidden, d)
        nn.init.zeros_(self.w2.weight); nn.init.zeros_(self.w2.bias)  # start at identity (residual)
    def forward(self, h):
        return h + self.w2(self.act(self.w1(h)))

@torch.no_grad()
def decode_from_soft(model, emb, soft, max_ans, eos):
    ids = []; cur = soft; past = None
    for _ in range(max_ans):
        out = model(inputs_embeds=cur, past_key_values=past, use_cache=True); past = out.past_key_values
        nxt = int(out.logits[:, -1, :].argmax(-1))
        if eos is not None and nxt == eos: break
        ids.append(nxt); cur = emb(torch.tensor([[nxt]], device=cur.device))
    return ids

def load_base(model_name, int8):
    from transformers import AutoModelForCausalLM
    kw = {}
    if int8:
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
        kw["device_map"] = "auto"
    else:
        kw["dtype"] = torch.float32
    m = AutoModelForCausalLM.from_pretrained(model_name, **kw).eval()
    for p in m.parameters(): p.requires_grad_(False)
    return m

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--head-cache", default=None)  # load LM head from a DIFFERENT cache (precision-transfer probe)
    ap.add_argument("--eval-cache", default=None)  # after training, head-eval the SAME bridge on another cache
    ap.add_argument("--model", default="gpt2")          # MUST match the cache's model
    ap.add_argument("--objective", choices=["regress", "head_ce", "full_ce"], default="head_ce")
    ap.add_argument("--eval", choices=["head", "decode"], default="head")
    ap.add_argument("--int8", action="store_true")      # GPU only; QLoRA-style frozen int8 base for full_ce/decode
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--bridge-hidden", type=int, default=0)
    ap.add_argument("--val-frac", type=float, default=0.2)
    ap.add_argument("--max-ans", type=int, default=16)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    torch.set_num_threads(args.threads); torch.manual_seed(0); random.seed(0)

    blob = torch.load(args.cache); rows = blob["rows"]; meta = blob.get("meta", {})
    if args.limit: rows = rows[:args.limit]
    H = rows[0]["h"].numel()
    HW = meta.get("head_w"); HB = meta.get("head_b")
    HW = HW.float() if HW is not None else None
    HB = HB.float() if HB is not None else None
    if args.head_cache:
        hb = torch.load(args.head_cache)["meta"]; HW = hb["head_w"].float()
        HB = hb.get("head_b"); HB = HB.float() if HB is not None else None
        print(f"[head] loaded from {args.head_cache}")

    need_base = (args.objective == "full_ce") or (args.eval == "decode")
    if (args.objective == "head_ce" or args.eval == "head") and HW is None:
        raise SystemExit("head_ce/head-eval need the cached LM head; re-run cache_states without --no-cache-head")
    tok = AutoTokenizer.from_pretrained(args.model)
    model = emb = eos = None
    if need_base:
        model = load_base(args.model, args.int8)
        emb = model.get_input_embeddings(); eos = tok.eos_token_id
        print(f"[base] loaded {args.model} int8={args.int8} (resident)")
    else:
        print("[base] NOT loaded -- base-free lane (cache + head only)")

    random.shuffle(rows); nval = max(1, int(len(rows) * args.val_frac))
    val, train = rows[:nval], rows[:nval] and rows[nval:] or rows
    if args.objective == "full_ce":
        for r in train + val:
            r["gold_ids"] = tok(" " + r["gold"], return_tensors="pt").input_ids
    bridge = Bridge(H, args.bridge_hidden or None)
    opt = torch.optim.Adam(bridge.parameters(), lr=args.lr)

    def head_logits(soft2d):  # [N,H] -> [N,V]
        return soft2d @ HW.t() + (HB if HB is not None else 0.0)

    t0 = time.perf_counter(); acc = 0.0
    for ep in range(args.epochs):
        bridge.train(); random.shuffle(train); tot = 0.0
        for r in train:
            h = r["h"].float().view(1, 1, H); soft = bridge(h)
            if args.objective == "regress":
                loss = ((soft.view(1, H) - r["gold_in_emb"].float().view(1, H)) ** 2).mean()
            elif args.objective == "head_ce":
                loss = nn.functional.cross_entropy(head_logits(soft.view(1, H)),
                                                   torch.tensor([r["gold_first_id"]]))
            else:  # full_ce
                g = r["gold_ids"].to(emb.weight.device)
                inp = torch.cat([soft.to(emb.weight.device), emb(g[:, :-1])], 1) if g.shape[1] > 1 else soft.to(emb.weight.device)
                logits = model(inputs_embeds=inp).logits
                loss = nn.functional.cross_entropy(logits.view(-1, logits.size(-1)), g.view(-1))
            opt.zero_grad(); loss.backward(); opt.step(); tot += float(loss)
        # eval
        bridge.eval(); cor = 0
        with torch.no_grad():
            for r in val:
                soft = bridge(r["h"].float().view(1, 1, H))
                if args.eval == "head":
                    cor += int(int(head_logits(soft.view(1, H)).argmax(-1)) == r["gold_first_id"])
                else:
                    ids = decode_from_soft(model, emb, soft.to(emb.weight.device), args.max_ans, eos)
                    cor += int(score_answer(tok.decode(ids), r["gold"]))
        acc = cor / len(val)
        print(f"[ep {ep+1}/{args.epochs}] loss={tot/max(1,len(train)):.4f} "
              f"{args.eval}_acc={acc:.3f} ({cor}/{len(val)}) {time.perf_counter()-t0:.0f}s", flush=True)


    def head_eval(rws):
        c = 0
        with torch.no_grad():
            for r in rws:
                lg = bridge(r["h"].float().view(1, 1, H)).view(1, H) @ HW.t() + (HB if HB is not None else 0.0)
                c += int(int(lg.argmax(-1)) == r["gold_first_id"])
        return c / max(1, len(rws))

    s = {"model": args.model, "objective": args.objective, "eval": args.eval, "int8": args.int8,
         "base_resident": need_base, "n_train": len(train), "n_val": len(val), "epochs": args.epochs,
         "hidden_size": H, "val_acc": round(acc, 3),
         "note": "mechanism proof: compare val_acc to the recorded zero-train no-cue B for this model/corpus"}
    if args.eval_cache:
        same_all = head_eval(rows)
        ec = torch.load(args.eval_cache)["rows"]
        if args.limit: ec = ec[:args.limit]
        cross_all = head_eval(ec)
        s["same_acc_all"] = round(same_all, 3); s["cross_acc_all"] = round(cross_all, 3)
        s["transfer_gap"] = round(same_all - cross_all, 3); s["eval_cache"] = args.eval_cache
        print(f"[transfer] same(train-precision)_all={same_all:.3f}  cross(eval-cache)_all={cross_all:.3f}  gap={same_all-cross_all:.3f}")
    print("\n=== SUMMARY ==="); print(json.dumps(s, indent=2))
    out = args.out or f"results_bridge_{args.objective}_{args.eval}.json"
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    json.dump(s, open(out, "w"), indent=2)
    torch.save(bridge.state_dict(), out.replace(".json", ".pt"))
    print(f"[saved] {out}")

if __name__ == "__main__":
    main()
