#!/bin/bash
cd ~/clearsynapse-run/repo/experiments/rung1_5_trained_bridge
source ~/clearsynapse-run/.venv/bin/activate
set -x
M="ibm-granite/granite-3.3-2b-instruct"; P=/tmp/probe_tasks.json
echo "=== CACHE fp32 ==="; python3 cache_states.py --model "$M" --corpus $P --max-latent 12 --out /tmp/g_fp32.pt
echo "=== CACHE int8 ==="; python3 cache_states.py --model "$M" --corpus $P --max-latent 12 --quant dynamic-int8 --no-cache-head --out /tmp/g_int8.pt
echo "=== MECHANISM (train head_ce on fp32, base-free head-eval) ==="; python3 train_bridge.py --cache /tmp/g_fp32.pt --model "$M" --objective head_ce --eval head --epochs 12 --out /tmp/probe_mechanism.json
echo "=== TRANSFER (train on int8 + fp32-head, cross-eval on fp32) ==="; python3 train_bridge.py --cache /tmp/g_int8.pt --head-cache /tmp/g_fp32.pt --model "$M" --objective head_ce --eval head --epochs 12 --eval-cache /tmp/g_fp32.pt --out /tmp/probe_transfer.json
echo "=== PROBE DONE ==="
