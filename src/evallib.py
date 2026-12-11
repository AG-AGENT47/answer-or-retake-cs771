"""Evaluation helpers: parse VLM outputs, score them, and build system curves."""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from common import (RESULTS, average_precision, load_vqa, normalize, prf,
                    vqa_accuracy)

ABSTAIN_PAT = re.compile(
    r"unanswerable|unsuitable|cannot be answered|can't be answered|can not be answered|"
    r"cannot answer|can't answer|unable to (?:answer|determine|tell|see)|"
    r"not (?:possible|able) to (?:answer|determine|tell)|insufficient")


_GT: dict = {}


def gt_all() -> dict:
    """Ground-truth annotations for both splits, keyed by question id."""
    if not _GT:
        for sp in ("train", "val"):
            _GT.update({d["qid"]: d for d in load_vqa(sp)})
    return _GT


def clean(text: str) -> str:
    t = text.strip().split("\n")[0].strip()
    t = re.sub(r"^(answer|a)\s*:\s*", "", t, flags=re.I)
    return t.strip().rstrip(".").strip()


def parse_answer(text: str) -> str:
    c = clean(text)
    if ABSTAIN_PAT.search(c.lower()):
        return "unanswerable"
    return c


def load_run(path: Path) -> pd.DataFrame:
    """Join a VLM output file with the ground-truth annotations."""
    gt = gt_all()
    rows = []
    for line in open(path):
        r = json.loads(line)
        g = gt[r["qid"]]
        pred = parse_answer(r["text"])
        first = r.get("first") or {}
        rows.append({
            "qid": r["qid"], "image": r["image"], "question": r["question"],
            "raw": r["text"], "pred": pred,
            "acc": vqa_accuracy(pred, g["human"]),
            "answer_type": g["answer_type"], "unans": 1 - g["answerable"],
            "abstained": int(pred == "unanswerable"),
            "mean_lp": r.get("mean_lp"), "min_lp": r.get("min_lp"),
            "lp_yes": first.get("yes"), "lp_no": first.get("no"), "lp_un": first.get("un"),
            "latency_s": r.get("latency_s"), "peak_gb": r.get("peak_gb"),
        })
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame) -> dict:
    """Headline metrics for one run."""
    out = {"n": len(df), "vqa_acc": float(df.acc.mean())}
    for t in ["yes/no", "number", "other", "unanswerable"]:
        s = df[df.answer_type == t]
        out[f"acc_{t}"] = float(s.acc.mean()) if len(s) else None
        out[f"n_{t}"] = int(len(s))
    out["abstain_rate"] = float(df.abstained.mean())
    out.update({f"abst_{k}": v for k, v in prf(df.unans.values, df.abstained.values).items()})
    ans = df[df.abstained == 0]
    out["acc_on_answered"] = float(ans.acc.mean()) if len(ans) else None
    return out


def selective_curve(df: pd.DataFrame, score: np.ndarray, n_points: int = 101):
    """Accuracy–coverage curve for abstaining on the highest-`score` questions.

    Returns arrays (threshold-quantile, coverage, selective accuracy, system accuracy)
    where system accuracy counts an abstention as the answer "unanswerable".
    """
    order = np.argsort(score)  # ascending: lowest abstention score answered first
    acc_ans = df.acc.values[order]
    # accuracy an abstention would obtain = fraction of humans answering unanswerable
    gt = gt_all()
    acc_abs = np.array([vqa_accuracy("unanswerable", gt[q]["human"]) for q in df.qid.values])[order]
    n = len(df)
    covs, sel, sysacc = [], [], []
    for k in np.linspace(0, n, n_points).astype(int):  # k answered
        if k == 0:
            covs.append(0.0); sel.append(np.nan)
        else:
            covs.append(k / n); sel.append(acc_ans[:k].mean())
        sysacc.append((acc_ans[:k].sum() + acc_abs[k:].sum()) / n)
    return np.array(covs), np.array(sel), np.array(sysacc)


def abstention_ap(df: pd.DataFrame, score: np.ndarray) -> float:
    return average_precision(df.unans.values, score)
