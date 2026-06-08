import argparse, json, os, sys, random
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_bridge import Bridge, decode_from_soft, load_base
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data"))
from scoring import score_answer
from transformers import AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--eval-cache", required=True)   # decode-eval on THIS cache's held-out val split
ap.add_argument("--bridge", required=True)        # path to .pt  OR  "identity" (untrained baseline)
ap.add_argument("--model", required=True)
ap.add_argument("--val-frac", type=float, default=0.2)
ap.add_argument("--max-ans", type=int, default=16)
ap.add_argument("--threads", type=int, default=8)
ap.add_argument("--label", default="")
a = ap.parse_args()
# replicate train_bridge's split EXACTLY so "val" = rows the bridge never trained on
torch.set_num_threads(a.threads); torch.manual_seed(0); random.seed(0)
d = torch.load(a.eval_cache); rows = d["rows"]; meta = d["meta"]
H = int(rows[0]["h"].numel())
HW = meta.get("head_w"); HB = meta.get("head_b")
random.shuffle(rows); nval = max(1, int(len(rows) * a.val_frac)); val = rows[:nval]
bridge = Bridge(H, None)
if a.bridge != "identity":
    bridge.load_state_dict(torch.load(a.bridge))
bridge.eval()
tok = AutoTokenizer.from_pretrained(a.model)
model = load_base(a.model, False); emb = model.get_input_embeddings(); eos = tok.eos_token_id
dec = head = 0
with torch.no_grad():
    for r in val:
        soft = bridge(r["h"].float().view(1, 1, H))
        ids = decode_from_soft(model, emb, soft.to(emb.weight.device), a.max_ans, eos)
        dec += int(score_answer(tok.decode(ids), r["gold"]))
        if HW is not None:
            lg = soft.view(1, H) @ HW.float().t() + (HB.float() if HB is not None else 0.0)
            head += int(int(lg.argmax(-1)) == r["gold_first_id"])
n = len(val)
print("[HONEST] " + json.dumps({"label": a.label, "bridge": os.path.basename(a.bridge),
      "eval_cache": os.path.basename(a.eval_cache), "n_val": n,
      "decode_acc": round(dec / n, 3),
      "head_acc": (round(head / n, 3) if HW is not None else None)}), flush=True)
