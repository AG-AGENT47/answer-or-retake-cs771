#!/bin/sh
# Small hyper-parameter search for the CLIP image+question detector.
# Selection uses the held-out training split only (see holdout_ap_mean in each JSON).
cd "$(dirname "$0")/.." && . .venv/bin/activate
export OMP_NUM_THREADS=1
run() { tag=$1; shift; nice -n 19 python src/train_detector.py --enc clip --use-q --tag hp_$tag --seeds 3 "$@" > logs/hp_$tag.log 2>&1; }
run h2048_d05   --hidden 2048 --dropout 0.5
run h512_d03    --hidden 512
run lr5e4_wd05  --lr 5e-4 --wd 0.05
run flaw10      --flaw-weight 1.0
run flaw025     --flaw-weight 0.25
