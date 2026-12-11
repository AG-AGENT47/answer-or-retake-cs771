#!/bin/sh
# The exact sequence of VLM experiments reported, in the order they were run.  Jobs are sequential
# because an 8 GB machine cannot run two models side by side; every run_vlm.py output is resumable.
# (SmolVLM: first 1000 validation questions of the fixed permutation; Qwen2.5-VL-3B: first 600.)
set -e
cd "$(dirname "$0")/.." && . .venv/bin/activate

# 1. zero-shot baselines, plain and abstain prompts
for m in smol500 smol22; do for mode in plain abstain; do python src/run_vlm.py --model $m --mode $mode --n 1000; done; done
for mode in plain abstain; do python src/run_vlm.py --model qwen3b --mode $mode --n 600; done

# 2. self-assessment: choose the phrasing on 150 held-out *training* questions, then run on validation
for v in selfassess selfassess2; do python src/run_vlm.py --model qwen3b --mode $v --n 150 --split holdout; done
BEST=$(python src/pick_selfassess.py | tail -1)
python src/run_vlm.py --model qwen3b --mode $BEST --n 400
for m in smol22 smol500; do python src/run_vlm.py --model $m --mode $BEST --n 600; done

# 3. QLoRA of SmolVLM-2.2B (4-bit): 800 micro-steps (one pass over 800 questions), effective batch 4
python src/prepare_local_model.py
python src/make_lora_data.py --n 3000
mkdir -p data/lora2k && head -2000 data/lora/train.jsonl > data/lora2k/train.jsonl && cp data/lora/valid.jsonl data/lora2k/valid.jsonl
python src/train_lora.py --model runs/models/smol22_384 --data data/lora2k --out runs/lora_smol22 \
  --iters 800 --accum 4 --lr 1e-4 --rank 16 --alpha 32 --dropout 0.05 > logs/lora_train.log 2>&1
python src/run_vlm.py --model smol22 --mode plain --n 1000 --adapter runs/lora_smol22 --tag lora

# 4. forced-answer decoding where the LoRA model abstains but the detector passes the question
python src/make_force_qids.py
python src/run_vlm.py --model smol22 --mode plain --n 1000 --adapter runs/lora_smol22 --tag lorabanun \
  --ban-un --qids-file results/vlm/force_qids_smol22.json

# 5. cost benchmark
python src/bench_cost.py --which detector,smol500,smol22,qwen3b
python src/bench_cost.py --which smol22 --adapter runs/lora_smol22 --tag lora
