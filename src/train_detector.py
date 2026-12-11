"""Retake detector: a lightweight multi-task head on frozen image/question features.

For every VizWiz-VQA question the head predicts
  * whether the question is unanswerable (primary task), and
  * six image-quality flaws (blur, too bright, too dark, framing, obstruction,
    rotation) plus a generic "unrecognizable" flag taken from the VizWiz Image
    Quality Issues annotations (majority of five workers).
Flaw labels are missing for a few hundred training images and are masked out of
the loss.

Training uses 90% of the VizWiz train split; the remaining 10% is the held-out
set used for early stopping, threshold selection and model selection.  The
official validation split is used only for the final report.

Usage example:
  python src/train_detector.py --enc clip --use-q --tag clip_iq
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CACHE, FLAWS, RESULTS, load_iq, load_vqa, prf, split_train_holdout  # noqa: E402

FEATS = CACHE / "feats"
TASKS = ["unans"] + FLAWS + ["unrec"]


def flaw_table(split: str) -> dict[str, np.ndarray]:
    """Per-image binary flaw vector (majority of 5 workers); order = FLAWS + unrec."""
    out = {}
    for d in load_iq(split):
        v = [int(d["flaws"][k] >= 3) for k in FLAWS] + [int(d["unrecognizable"] >= 3)]
        out[d["image"]] = np.array(v, dtype=np.float32)
    return out


def load_feats(enc: str, split: str):
    z = np.load(FEATS / f"{enc}_img_{split}.npz")
    img = {n: i for i, n in enumerate(z["names"])}
    q = np.load(FEATS / f"{enc}_q_{split}.npz")
    return img, z["emb"].astype(np.float32), q["emb"].astype(np.float32)


def build(split: str, encs: list[str], use_q: bool, use_hand: bool, inter: bool, use_img: bool = True):
    data = load_vqa(split)
    flaws = flaw_table(split)
    parts = []
    for enc in encs:
        img_idx, img_emb, q_emb = load_feats(enc, split)
        rows = np.array([img_idx[d["image"]] for d in data])
        I = img_emb[rows]
        if use_img:
            parts.append(I)
        if use_q:
            parts.append(q_emb)
            if inter and use_img:
                parts.append(I * q_emb * 10.0)
    if use_hand:
        z = np.load(FEATS / f"hand_{split}.npz")
        idx = {n: i for i, n in enumerate(z["names"])}
        H = z["feats"][np.array([idx[d["image"]] for d in data])]
        parts.append(H)
    X = np.concatenate(parts, axis=1).astype(np.float32)
    y = np.zeros((len(data), len(TASKS)), dtype=np.float32)
    m = np.zeros_like(y)
    for i, d in enumerate(data):
        y[i, 0] = 1.0 - d["answerable"]
        m[i, 0] = 1.0
        if d["image"] in flaws:
            y[i, 1:] = flaws[d["image"]]
            m[i, 1:] = 1.0
    return data, X, y, m


class Head(nn.Module):
    def __init__(self, d_in, hidden, p, n_out):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, hidden), nn.GELU(), nn.Dropout(p),
            nn.Linear(hidden, hidden // 2), nn.GELU(), nn.Dropout(p),
            nn.Linear(hidden // 2, n_out),
        )

    def forward(self, x):
        return self.net(x)


def fit(Xtr, ytr, mtr, Xho, yho, mho, args, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = "cpu"  # tiny model; CPU is faster than MPS launch overhead
    model = Head(Xtr.shape[1], args.hidden, args.dropout, len(TASKS)).to(dev)
    if args.linear:
        model = nn.Linear(Xtr.shape[1], len(TASKS)).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    Xt, yt, mt = map(torch.tensor, (Xtr, ytr, mtr))
    Xh = torch.tensor(Xho)
    w = torch.tensor([1.0] + [args.flaw_weight] * (len(TASKS) - 1))
    best, best_state, bad = -1, None, 0
    for ep in range(args.epochs):
        model.train()
        perm = torch.randperm(len(Xt))
        for i in range(0, len(perm), args.bs):
            b = perm[i:i + args.bs]
            logit = model(Xt[b])
            loss = (nn.functional.binary_cross_entropy_with_logits(logit, yt[b], reduction="none") * mt[b] * w).sum()
            loss = loss / mt[b][:, 0].sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            p = torch.sigmoid(model(Xh)).numpy()
        ap = average_precision_score(yho[:, 0], p[:, 0])
        if ap > best:
            best, bad = ap, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= args.patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model, best


def predict(model, X):
    with torch.no_grad():
        return torch.sigmoid(model(torch.tensor(X))).numpy()


def best_f1_threshold(y, p):
    ts = np.linspace(0.02, 0.98, 97)
    f = [prf(y, p >= t)["f1"] for t in ts]
    return float(ts[int(np.argmax(f))])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--enc", default="clip", help="clip | siglip | clip+siglip")
    ap.add_argument("--use-q", action="store_true")
    ap.add_argument("--hand", action="store_true")
    ap.add_argument("--q-only", action="store_true", help="question embedding only (no image)")
    ap.add_argument("--inter", action="store_true", help="add image*question interaction")
    ap.add_argument("--no-enc", action="store_true", help="hand-crafted features only")
    ap.add_argument("--linear", action="store_true")
    ap.add_argument("--hidden", type=int, default=1024)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-2)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--flaw-weight", type=float, default=0.5)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()

    encs = [] if args.no_enc else args.enc.split("+")
    data_tr, X, y, m = build("train", encs, args.use_q, args.hand, args.inter, not args.q_only)
    data_va, Xv, yv, mv = build("val", encs, args.use_q, args.hand, args.inter, not args.q_only)
    tr_idx, ho_idx = split_train_holdout(len(data_tr))
    mu, sd = X[tr_idx].mean(0), X[tr_idx].std(0) + 1e-6
    norm = lambda a: ((a - mu) / sd).astype(np.float32)  # noqa: E731
    Xn, Xvn = norm(X), norm(Xv)

    P_ho, P_va, aps = [], [], []
    for s in range(args.seeds):
        model, ap_ho = fit(Xn[tr_idx], y[tr_idx], m[tr_idx], Xn[ho_idx], y[ho_idx], m[ho_idx], args, s)
        P_ho.append(predict(model, Xn[ho_idx]))
        P_va.append(predict(model, Xvn))
        aps.append(ap_ho)
        print(f"seed {s}: holdout AP(unans) = {ap_ho:.4f}", flush=True)

    # per-seed metrics on validation, ensemble metrics from the mean probability
    def metrics(p_ho, p_va):
        t_un = best_f1_threshold(y[ho_idx, 0], p_ho[:, 0])
        yt = yv[:, 0].astype(bool)
        res = {
            "unans_ap": float(average_precision_score(yt, p_va[:, 0])),
            "unans_auc": float(roc_auc_score(yt, p_va[:, 0])),
            "unans_threshold": t_un,
            **{f"unans_{k}": v for k, v in prf(yt, p_va[:, 0] >= t_un).items()},
            "flaws": {},
        }
        for j, name in enumerate(FLAWS + ["unrec"], start=1):
            msk = mv[:, j] > 0
            yh = y[ho_idx, j][m[ho_idx, j] > 0]
            ph = p_ho[:, j][m[ho_idx, j] > 0]
            t = best_f1_threshold(yh, ph)
            yy, pp = yv[msk, j].astype(bool), p_va[msk, j]
            res["flaws"][name] = {
                "ap": float(average_precision_score(yy, pp)) if yy.any() else None,
                "threshold": t, "prevalence": float(yy.mean()),
                **prf(yy, pp >= t),
            }
        res["flaw_macro_f1"] = float(np.mean([v["f1"] for v in res["flaws"].values()]))
        res["flaw_macro_ap"] = float(np.mean([v["ap"] for v in res["flaws"].values() if v["ap"] is not None]))
        return res

    per_seed = [metrics(a, b) for a, b in zip(P_ho, P_va)]
    ens = metrics(np.mean(P_ho, 0), np.mean(P_va, 0))
    summary = {
        "args": vars(args), "n_features": int(X.shape[1]),
        "holdout_ap_mean": float(np.mean(aps)), "ensemble": ens,
        "seed_mean": {k: float(np.mean([r[k] for r in per_seed]))
                      for k in ["unans_ap", "unans_auc", "unans_f1", "unans_precision",
                                "unans_recall", "flaw_macro_f1", "flaw_macro_ap"]},
        "seed_std": {k: float(np.std([r[k] for r in per_seed]))
                     for k in ["unans_ap", "unans_auc", "unans_f1", "flaw_macro_f1", "flaw_macro_ap"]},
    }
    out = RESULTS / "detector"
    out.mkdir(parents=True, exist_ok=True)
    json.dump(summary, open(out / f"{args.tag}.json", "w"), indent=1)
    np.savez(out / f"{args.tag}_preds.npz",
             qids_val=np.array([d["qid"] for d in data_va]), p_val=np.mean(P_va, 0),
             qids_ho=np.array([data_tr[i]["qid"] for i in ho_idx]), p_ho=np.mean(P_ho, 0),
             tasks=np.array(TASKS))
    print(json.dumps({k: summary[k] for k in ["seed_mean", "seed_std"]}, indent=1))
    print("ensemble AP/F1:", round(ens["unans_ap"], 4), round(ens["unans_f1"], 4),
          "flaw macro-F1:", round(ens["flaw_macro_f1"], 4))


if __name__ == "__main__":
    main()
