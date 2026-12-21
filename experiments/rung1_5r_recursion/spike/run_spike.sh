#!/usr/bin/env bash
# SYN-WO-1000 spike runner. Never two model processes on the B70 at once.
#   run_spike.sh cpu      Q1 reference (cpu-fp32) and cpu-bf16 arms, capped scope, 12 threads
#   run_spike.sh xpu      Q3 memory, Q2 port (masked, full), Q6 NL arm            (first pass, 2026-12-21)
#   run_spike.sh rest     waits for any running spike job on the B70, then Q1 xpu arm, Q3b, Q5 capture,
#                         Q2 masked + full again (run-to-run spread), then the Q2 port on cpu-fp32
# Logs: $CLEARSYNAPSE_RUN_DIR/logs (default ~/clearsynapse-run/logs). Every run writes its own ledger entry.
set -u
RUN="${CLEARSYNAPSE_RUN_DIR:-$HOME/clearsynapse-run}"; PY="$RUN/.venv/bin/python"; LOG="$RUN/logs"
cd "$(dirname "$0")"; mkdir -p "$LOG"
export XDG_RUNTIME_DIR="/run/user/$(id -u)" HF_HUB_OFFLINE=1
capped() { systemd-run --user --scope -q -p MemoryMax=32G -p MemorySwapMax=0 -- env OMP_NUM_THREADS=12 "$PY" "$@"; }
step() {
  local name=$1 rc; shift
  echo "[$(date -u +%FT%TZ)] start $name"
  "$@" >"$LOG/$name.log" 2>&1; rc=$?
  echo "[$(date -u +%FT%TZ)] end $name exit=$rc"
}
case "${1:-}" in
  cpu) step q1-cpu-fp32 capped q1_parity.py --arm cpu-fp32; step q1-cpu-bf16 capped q1_parity.py --arm cpu-bf16 ;;
  xpu)
    step q3-memory "$PY" q3_memory.py
    step q2-port-masked "$PY" q2_port.py --receiver masked
    step q2-port-full "$PY" q2_port.py --receiver full
    step q6-nl-arm "$PY" q6_nl_arm.py ;;
  rest)
    while pgrep -f '[q][0-9]_[a-z_]*\.py' >/dev/null; do sleep 20; done
    step q1-xpu-bf16 "$PY" q1_parity.py --arm xpu-bf16
    step q3b-grad-health "$PY" q3b_grad_health.py
    step q5-capture "$PY" q5_capture.py
    step q2-port-masked-rerun "$PY" q2_port.py --receiver masked
    step q2-port-full-rerun "$PY" q2_port.py --receiver full
    step q2-port-masked-cpu capped q2_port.py --receiver masked --device cpu --dtype fp32 ;;
  *) echo "usage: $0 cpu|xpu|rest" >&2; exit 2 ;;
esac
