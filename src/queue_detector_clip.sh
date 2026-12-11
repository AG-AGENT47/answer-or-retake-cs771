#!/bin/sh
cd "$(dirname "$0")/.." && . .venv/bin/activate
export OMP_NUM_THREADS=2
python src/train_detector.py --enc clip --tag clip_img            --seeds 5
python src/train_detector.py --enc clip --use-q --tag clip_img_q  --seeds 5
python src/train_detector.py --enc clip --use-q --inter --tag clip_img_q_inter --seeds 5
python src/train_detector.py --enc clip --use-q --hand --tag clip_img_q_hand --seeds 5
python src/train_detector.py --no-enc --hand --tag hand_only --seeds 5
python src/train_detector.py --enc clip --use-q --linear --lr 1e-3 --tag clip_img_q_linear --seeds 5
