#!/bin/sh
# Reproduces every number in the report, from raw downloads to tables and figures.
# Expect many hours on an 8 GB Apple-silicon machine (see README.md for timings).
set -e
cd "$(dirname "$0")"
python3 -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt

# 1. Data: annotations + images (official VizWiz hosts), model weights (Hugging Face)
sh src/download_data.sh
python src/prepare_images.py train val          # 512-px copies read straight from the zips

# 2. Frozen features, then the retake detector and its ablations
python src/extract_features.py clip hand
sh src/queue_detector_clip.sh
python src/train_detector.py --enc clip --use-q --q-only --tag clip_q_only --seeds 5

# 3. All VLM experiments (zero-shot, self-assessment, QLoRA, forced-answer decoding, cost) -- sequential
sh src/run_vlm_experiments.sh

# 4. Retake-instruction agreement, tables, figures and report text
python src/retake.py clip_img_q
python src/analyze.py clip_img_q
python src/make_examples.py
# GPU part (Qwen3-VL / Qwen2.5-VL bf16 on the full validation split, LoRA of Qwen3-VL-4B):
# run gcp/launch.sh, which sets up one L4 VM and runs gcp/vm_queue.sh, vm_lora.sh, vm_lora_forced.sh;
# fetch the outputs with gcp/pull.sh, then rerun src/analyze.py.
