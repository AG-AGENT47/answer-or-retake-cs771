#!/bin/bash
# Runs ON the GPU VM. Sequential, resumable job queue (each run_vlm_hf.py output is appended / skipped).
# Order = priority: Qwen3-VL-4B (promised in the mid-term), the Qwen2.5-VL-3B bf16 full-val anchor,
# then Qwen3-VL-8B and -2B for a size sweep.  n=4319 = the whole official validation split.
set -uo pipefail
cd "$(dirname "$0")/.." && . .venv/bin/activate
export HF_HUB_ENABLE_HF_TRANSFER=0
run() { echo "=== $(date -u +%H:%M) $*"; python src/run_vlm_hf.py "$@" || echo "!!! FAILED: $*"; }
run --model qwen3vl4b --mode plain --n 32 --bs 16 --tag smoke      # smoke test
for m in qwen3vl4b qwen25vl3b qwen3vl8b qwen3vl2b; do
  for mode in plain abstain selfassess2; do
    run --model $m --mode $mode --n 4319 --bs 16
  done
done
echo "=== ALL DONE $(date -u)"
touch logs/QUEUE_DONE
