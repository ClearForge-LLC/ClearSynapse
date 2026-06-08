#!/bin/bash
cd ~/clearsynapse-run/repo/experiments/rung1_5_trained_bridge
source ~/clearsynapse-run/.venv/bin/activate
set -x
M="ibm-granite/granite-3.3-2b-instruct"; D=~/clearsynapse-run
echo "=== rebuild corpus (GSM8K + synthetic) ==="
python ~/clearsynapse-run/repo/data/corpus.py
python - <<'PY'
import json, os, random
c = json.load(open(os.path.expanduser("~/clearsynapse-run/repo/data/corpus/clearsynapse_corpus.json")))
syn = [t for t in c if t["source"].startswith("synthetic")]
gsm = [t for t in c if t["source"].startswith("gsm8k")]
random.seed(0); random.shuffle(gsm)
probe = syn + gsm[:160]
out = [{"id": t.get("id", str(i)), "q": t["q"], "a": t["a"], "difficulty": t.get("difficulty")} for i, t in enumerate(probe)]
json.dump(out, open(os.path.expanduser("~/clearsynapse-run/probe_tasks.json"), "w"))
print("probe_tasks:", len(out), "| synthetic", len(syn), "| gsm", len(gsm[:160]))
PY
P=$D/probe_tasks.json
echo "=== CACHE fp32 ==="; python3 cache_states.py --model "$M" --corpus $P --max-latent 12 --out $D/g_fp32.pt
echo "=== CACHE int8 ==="; python3 cache_states.py --model "$M" --corpus $P --max-latent 12 --quant dynamic-int8 --no-cache-head --out $D/g_int8.pt
echo "=== TRAIN mechanism (fp32, head_ce) ==="; python3 train_bridge.py --cache $D/g_fp32.pt --model "$M" --objective head_ce --eval head --epochs 12 --out $D/mech.json
echo "=== TRAIN transfer (int8 + fp32 head) ==="; python3 train_bridge.py --cache $D/g_int8.pt --head-cache $D/g_fp32.pt --model "$M" --objective head_ce --eval head --epochs 12 --out $D/xfer.json
echo "=== HONEST DECODE EVAL (held-out val, matched to floor metric) ==="
python3 honest_eval.py --eval-cache $D/g_fp32.pt --bridge identity   --model "$M" --label baseline_floor_fp32
python3 honest_eval.py --eval-cache $D/g_fp32.pt --bridge $D/mech.pt  --model "$M" --label mechanism_fp32
python3 honest_eval.py --eval-cache $D/g_int8.pt --bridge $D/xfer.pt  --model "$M" --label transfer_same_int8
python3 honest_eval.py --eval-cache $D/g_fp32.pt --bridge $D/xfer.pt  --model "$M" --label transfer_cross_fp32
echo "=== HONEST PROBE DONE ==="
