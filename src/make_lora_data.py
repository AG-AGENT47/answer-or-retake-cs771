"""Build the JSONL training set for QLoRA fine-tuning (mlx_vlm.train format).

Each example is a one-turn conversation: the VizWiz question with the same
short-answer instruction used for the zero-shot "plain" baseline, and the
majority human answer as the target.  Questions whose majority answer is
"unanswerable"/"unsuitable" keep the target "unanswerable".  The 10% held-out
subset of the train split (used by the detector for model selection) is never
used for training.

Usage: python src/make_lora_data.py --n 3000
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CACHE, ROOT, load_vqa, majority_answer, split_train_holdout  # noqa: E402
from run_vlm import SHORT  # noqa: E402


def row(d, split):
    return {
        "images": [str(CACHE / "img512" / split / d["image"])],
        "messages": [
            {"role": "user", "content": f"{d['question']}\n{SHORT}"},
            {"role": "assistant", "content": majority_answer(d["human"])},
        ],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--n-valid", type=int, default=200)
    ap.add_argument("--out", default=str(ROOT / "data" / "lora"))
    a = ap.parse_args()
    data = load_vqa("train")
    tr_idx, ho_idx = split_train_holdout(len(data))
    rng = np.random.default_rng(1)
    pick = rng.permutation(tr_idx)[: a.n]
    val = rng.permutation(ho_idx)[: a.n_valid]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "train.jsonl", "w") as f:
        for i in pick:
            f.write(json.dumps(row(data[i], "train")) + "\n")
    with open(out / "valid.jsonl", "w") as f:
        for i in val:
            f.write(json.dumps(row(data[i], "train")) + "\n")
    frac = np.mean([majority_answer(data[i]["human"]) == "unanswerable" for i in pick])
    print(f"wrote {len(pick)} train / {len(val)} valid examples; unanswerable share = {frac:.3f}")


if __name__ == "__main__":
    main()
