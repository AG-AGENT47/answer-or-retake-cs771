"""Shared data loading, answer normalisation and metrics for the VizWiz study.

All paths are relative to the project root so that the code can be run from any
working directory.
"""
from __future__ import annotations

import itertools
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
CACHE = ROOT / "data" / "cache"
RESULTS = ROOT / "results"
FIGS = ROOT / "figures"

FLAWS = ["BLR", "BRT", "DRK", "FRM", "OBS", "ROT"]  # NON/OTH handled separately
FLAW_NAMES = {
    "BLR": "blur", "BRT": "too bright", "DRK": "too dark",
    "FRM": "framing", "OBS": "obstruction", "ROT": "rotation",
}

# --------------------------------------------------------------------------
# Annotations
# --------------------------------------------------------------------------

def load_vqa(split: str) -> list[dict]:
    """Return the VizWiz-VQA annotations for `split` in {'train','val'}."""
    with open(RAW / "vqa_ann" / f"{split}.json") as f:
        data = json.load(f)
    for i, d in enumerate(data):
        d["qid"] = f"{split}_{i}"
        d["split"] = split
        d["human"] = [a["answer"] for a in d["answers"]]
    return data


def load_iq(split: str) -> list[dict]:
    with open(RAW / "iq_ann" / f"{split}.json") as f:
        return json.load(f)


# --------------------------------------------------------------------------
# Answer normalisation and VQA accuracy (after the official VQA evaluation)
# --------------------------------------------------------------------------

_ARTICLES = {"a", "an", "the"}
_NUM = {
    "none": "0", "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
    "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10",
}
_PUNCT = re.compile(r"[;/\[\]\"{}()=+\\_\-><@`,?!*#%^&$:~|]")
_PERIOD = re.compile(r"(?!<=\d)(\.)(?!\d)")
_COMMA_NUM = re.compile(r"(?<=\d)(,)+(?=\d)")


def normalize(ans: str) -> str:
    ans = ans.replace("\n", " ").replace("\t", " ").strip().lower()
    ans = _COMMA_NUM.sub("", ans)
    ans = _PUNCT.sub(" ", ans)
    ans = _PERIOD.sub("", ans)
    toks = [_NUM.get(t, t) for t in ans.split() if t not in _ARTICLES]
    return " ".join(toks)


UNANS = {"unanswerable", "unsuitable"}


def _canon(a: str) -> str:
    n = normalize(a)
    return "unanswerable" if n in UNANS else n


def vqa_accuracy(pred: str, humans: list[str]) -> float:
    """Standard VQA accuracy: mean over leave-one-out subsets of min(#match/3, 1)."""
    p = _canon(pred)
    h = [_canon(x) for x in humans]
    accs = []
    for i in range(len(h)):
        others = h[:i] + h[i + 1:]
        accs.append(min(sum(o == p for o in others) / 3.0, 1.0))
    return float(np.mean(accs))


def majority_answer(humans: list[str]) -> str:
    c = Counter(_canon(x) for x in humans)
    return c.most_common(1)[0][0]


# --------------------------------------------------------------------------
# Abstention metrics
# --------------------------------------------------------------------------

def prf(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    y_true = np.asarray(y_true).astype(bool)
    y_pred = np.asarray(y_pred).astype(bool)
    tp = int((y_true & y_pred).sum())
    fp = int((~y_true & y_pred).sum())
    fn = int((y_true & ~y_pred).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": p, "recall": r, "f1": f, "tp": tp, "fp": fp, "fn": fn}


def average_precision(y_true: np.ndarray, score: np.ndarray) -> float:
    from sklearn.metrics import average_precision_score
    return float(average_precision_score(y_true, score))


def bootstrap_ci(values: np.ndarray, stat=np.mean, n: int = 2000, seed: int = 0,
                 alpha: float = 0.05) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    values = np.asarray(values)
    idx = rng.integers(0, len(values), size=(n, len(values)))
    stats = np.array([stat(values[i]) for i in idx])
    return float(np.quantile(stats, alpha / 2)), float(np.quantile(stats, 1 - alpha / 2))


def split_train_holdout(n: int, frac: float = 0.1, seed: int = 0):
    """Deterministic train / model-selection split of the VizWiz train set."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    k = int(n * frac)
    return np.sort(perm[k:]), np.sort(perm[:k])
