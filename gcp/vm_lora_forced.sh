#!/bin/bash
# Runs ON the GPU VM after vm_lora.sh: forced-answer re-decoding where the LoRA model abstains but the detector passes.
set -uo pipefail
cd "$(dirname "$0")/.." && . .venv/bin/activate
until [ -f logs/LORA_DONE ]; do sleep 60; done
python src/make_force_qids.py qwen3vl4b && \
python src/run_vlm_hf.py --model qwen3vl4b --mode plain --n 4319 --bs 16 --adapter runs/lora_qwen3vl4b \
  --tag lorabanun --ban-un --qids-file results/vlm/force_qids_qwen3vl4b.json
echo "=== FORCED DONE $(date -u)"; touch logs/FORCED_DONE
