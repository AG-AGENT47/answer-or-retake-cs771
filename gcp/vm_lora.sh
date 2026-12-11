#!/bin/bash
# Runs ON the GPU VM after vm_queue.sh: LoRA of Qwen3-VL-4B, then evaluation on the full validation split.
set -uo pipefail
cd "$(dirname "$0")/.." && . .venv/bin/activate
until [ -f logs/QUEUE_DONE ] && [ -f logs/TRAIN_IMAGES_DONE ]; do sleep 60; done
echo "=== $(date -u +%H:%M) smoke"
python src/train_lora_hf.py --model qwen3vl4b --n 64 --n-valid 16 --eval-every 2 --out runs/lora_smoke || { echo "!!! LORA SMOKE FAILED"; exit 1; }
echo "=== $(date -u +%H:%M) train"
python src/train_lora_hf.py --model qwen3vl4b --n 8000 --out runs/lora_qwen3vl4b || { echo "!!! LORA FAILED"; exit 1; }
echo "=== $(date -u +%H:%M) eval"
python src/run_vlm_hf.py --model qwen3vl4b --mode plain --n 4319 --bs 16 --adapter runs/lora_qwen3vl4b --tag lora
echo "=== LORA ALL DONE $(date -u)"; touch logs/LORA_DONE
