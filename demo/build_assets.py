"""Build the single file the live demo needs: demo/assets/demo_model.pt

Contents
  * the retake detector (5-seed MLP ensemble on frozen CLIP ViT-B/16 image + question
    embeddings), trained exactly like `src/train_detector.py --enc clip --use-q`
    with the default hyper-parameters, plus its input normalisation and thresholds;
  * the reference distributions used by the best configuration of the final report,
    "Detector + VLM P(unans.), rank mean" with Qwen3-VL-4B (F1 0.79, FAR 17.4%):
      - detector P(unanswerable) on the 4,319 validation questions,
      - Qwen3-VL-4B log P("unanswerable" as first token) under the abstain prompt
        on the same questions (results/vlm/qwen3vl4b_zs_abstain_val.jsonl),
    and the fused-score cutoff that reproduces the detector's abstention rate.

At demo time a new photo gets a percentile under each reference distribution; the
mean of the two percentiles is compared with the cutoff (the same parameter-free
rank-mean fusion and matched-rate threshold as src/analyze.py).

Usage (needs data/cache/feats from src/extract_features.py):
  python demo/build_assets.py [dir with {qwen3vl4b,qwen3vl2b}_zs_abstain_val.jsonl]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from common import FLAWS, split_train_holdout  # noqa: E402
from train_detector import TASKS, best_f1_threshold, build, fit, predict  # noqa: E402

ARGS = SimpleNamespace(linear=False, hidden=1024, dropout=0.3, lr=1e-3, wd=1e-2, bs=256,
                       epochs=40, patience=8, flaw_weight=0.5)
SEEDS = 5


VLMS = {"qwen3vl4b": "Qwen/Qwen3-VL-4B-Instruct", "qwen3vl2b": "Qwen/Qwen3-VL-2B-Instruct"}


def main(vlm_dir: Path):
    data_tr, X, y, m = build("train", ["clip"], True, False, False)
    data_va, Xv, yv, mv = build("val", ["clip"], True, False, False)
    tr, ho = split_train_holdout(len(data_tr))
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
    norm = lambda a: ((a - mu) / sd).astype(np.float32)  # noqa: E731
    Xn, Xvn = norm(X), norm(Xv)

    states, P_ho, P_va = [], [], []
    for s in range(SEEDS):
        model, ap = fit(Xn[tr], y[tr], m[tr], Xn[ho], y[ho], m[ho], ARGS, s)
        states.append({k: v.half() for k, v in model.state_dict().items()})
        P_ho.append(predict(model, Xn[ho]))
        P_va.append(predict(model, Xvn))
        print(f"seed {s}: held-out AP {ap:.4f}", flush=True)
    p_ho, p_va = np.mean(P_ho, 0), np.mean(P_va, 0)

    tau = best_f1_threshold(y[ho, 0], p_ho[:, 0])
    flaw_th = {}
    for j, k in enumerate(FLAWS + ["unrec"], start=1):
        msk = m[ho, j] > 0
        flaw_th[k] = best_f1_threshold(y[ho, j][msk], p_ho[:, j][msk])
    ap_val = average_precision_score(yv[:, 0], p_va[:, 0])
    print(f"ensemble validation AP {ap_val:.4f} (report: 0.805), tau {tau:.3f}")

    # ---- fusion references with each VLM's own P(unanswerable)
    qids = [d["qid"] for d in data_va]
    s_det = p_va[:, 0]
    n = len(s_det)
    rate = float((s_det >= tau).mean())
    unans = yv[:, 0] > 0
    fusion, scores = {}, {"qids": np.array(qids), "p": p_va}
    for key, path in VLMS.items():
        f = vlm_dir / f"{key}_zs_abstain_val.jsonl"
        if not f.exists():
            print("missing", f)
            continue
        recs = {}
        for line in open(f):
            if line.strip():
                r = json.loads(line)
                recs[r["qid"]] = (r.get("first") or {}).get("un")
        lp = np.array([np.nan if recs.get(q) is None else recs[q] for q in qids], dtype=float)
        fin = np.isfinite(lp)
        lp = np.clip(np.where(np.isnan(lp), np.median(lp[fin]), lp), lp[fin].min(), lp[fin].max())
        fused = (rankdata(s_det) + rankdata(lp)) / (2.0 * n)
        k = int(round(rate * n))
        cutoff = float(np.sort(fused)[::-1][k - 1])  # abstain iff fused >= cutoff
        abst = fused >= cutoff
        tp = (abst & unans).sum()
        P, R = tp / abst.sum(), tp / unans.sum()
        res = {"P": float(P), "R": float(R), "F1": float(2 * P * R / (P + R)), "FAR": float(abst[~unans].mean()),
               "AP": float(average_precision_score(unans, fused))}
        print(key, {k_: round(v, 3) for k_, v in res.items()}, "cutoff", round(cutoff, 4))
        fusion[key] = {"repo": path, "ref_lp_un": torch.tensor(np.sort(lp)), "cutoff": cutoff, "val": res}
        scores[f"lp_un_{key}"], scores[f"fused_{key}"] = lp, fused
    print("report, Qwen3-VL-4B: P 0.71 R 0.89 F1 0.79 FAR 0.174 AP 0.869; Qwen3-VL-2B AP 0.858")

    out = Path(__file__).resolve().parent / "assets"
    out.mkdir(exist_ok=True)
    torch.save({
        "tasks": TASKS, "flaws": FLAWS + ["unrec"], "d_in": int(X.shape[1]),
        "hidden": ARGS.hidden, "dropout": ARGS.dropout, "states": states,
        "mu": torch.tensor(mu), "sd": torch.tensor(sd),
        "tau": float(tau), "flaw_thresholds": flaw_th,
        "ref_det": torch.tensor(np.sort(s_det)), "abstain_rate": rate, "fusion": fusion,
        "clip": ["ViT-B-16-quickgelu", "openai"], "val_ap": float(ap_val),
    }, out / "demo_model.pt")
    # per-question scores, used only to pick backup example photos
    np.savez(out / "val_scores.npz", **scores)
    print("wrote", out / "demo_model.pt")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results" / "vlm")
