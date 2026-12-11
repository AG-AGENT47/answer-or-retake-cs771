"""Aggregate every result file into the tables and figures used in the reports.

Outputs
  results/tables/*.tex      booktabs tables (generated; not tracked in git)
  results/summary.json      all headline numbers in machine-readable form
  figures/*.pdf, *.png      figures

All system-level numbers are computed on the same fixed random subset of the
official validation split (the first N questions of one seeded permutation),
because the VLM runs are expensive.  The retake detector is additionally
evaluated on the complete validation split.

Gating thresholds are always chosen on the held-out 10% of the training split
(never on validation).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import FIGS, FLAW_NAMES, FLAWS, RESULTS, bootstrap_ci, prf, vqa_accuracy  # noqa: E402
from evallib import gt_all, load_run, summarize  # noqa: E402
from sklearn.metrics import average_precision_score, precision_recall_curve  # noqa: E402

TAB = RESULTS / "tables"
TAB.mkdir(parents=True, exist_ok=True)
FIGS.mkdir(parents=True, exist_ok=True)
VLM = RESULTS / "vlm"
NAMES = {"qwen3b": "Qwen2.5-VL-3B (4-bit)", "smol22": "SmolVLM-2.2B (4-bit)",
         "smol500": "SmolVLM-500M (bf16)",
         # GPU (bf16, whole validation split)
         "qwen25vl3b": "Qwen2.5-VL-3B (bf16)", "qwen3vl2b": "Qwen3-VL-2B", "qwen3vl4b": "Qwen3-VL-4B",
         "qwen3vl8b": "Qwen3-VL-8B"}
GPU_MODELS = {"qwen25vl3b", "qwen3vl2b", "qwen3vl4b", "qwen3vl8b"}
N_VAL = 4319
ZS_MODELS = ["smol500", "smol22", "qwen3b", "qwen25vl3b", "qwen3vl2b", "qwen3vl4b", "qwen3vl8b"]
SUMMARY: dict = {}

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "figure.dpi": 150,
    "axes.spines.top": False, "axes.spines.right": False, "font.family": "serif",
})
COL = {"detector": "#1b6ca8", "selfassess": "#c4511f", "confidence": "#6b8e23",
       "abstain": "#8e44ad", "oracle": "#444444", "lora": "#b8860b"}


def f3(x, d=3):
    return "--" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{d}f}"


def pct(x, d=1):
    return "--" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{100*x:.{d}f}"


def run_path(model, tag, mode, split="val"):
    return VLM / f"{model}_{tag}_{mode}_{split}.jsonl"


def load_if(path):
    return load_run(path) if path.exists() and path.stat().st_size else None


def _clean(v):
    v = np.asarray(v, dtype=float)
    fin = np.isfinite(v)
    if not fin.any():
        return np.zeros_like(v)
    lo, hi = v[fin].min(), v[fin].max()
    v = np.where(np.isnan(v), np.median(v[fin]), v)
    return np.clip(v, lo, hi)


def score_of(df, kind):
    """Continuous abstention score (higher = more likely unanswerable)."""
    if kind == "confidence":
        return _clean(-df.mean_lp.astype(float).values)
    if kind == "selfassess":
        return _clean((df.lp_no.astype(float) - df.lp_yes.astype(float)).values)
    if kind == "abstain":
        return _clean(df.lp_un.astype(float).values)
    raise KeyError(kind)


# --------------------------------------------------------------------------
# Table 1: zero-shot VLMs
# --------------------------------------------------------------------------

def table_zero_shot(n_expected):
    rows, summ = [], {}
    choice = None
    if (RESULTS / "selfassess_choice.json").exists():
        choice = json.load(open(RESULTS / "selfassess_choice.json"))["chosen"]
    for m in ZS_MODELS:
        for mode in ["plain", "abstain", "selfassess"]:
            path = run_path(m, "zs", choice if mode == "selfassess" else mode) if (mode != "selfassess" or choice) else None
            df = load_if(path) if path else None
            if df is None or (m in GPU_MODELS and len(df) < N_VAL):  # skip unfinished GPU runs
                continue
            s = summarize(df)
            lo, hi = bootstrap_ci(df.acc.values)
            s["acc_ci"] = [lo, hi]
            if mode == "selfassess":
                sc = score_of(df, "selfassess")
                flag = (sc > 0)  # natural rule: P(no) > P(yes)
                pr = prf(df.unans.values, flag)
                s.update({"abstain_rate": float(flag.mean()), "abst_precision": pr["precision"],
                          "abst_recall": pr["recall"], "abst_f1": pr["f1"]})
                for k in ["vqa_acc", "acc_yes/no", "acc_number", "acc_other", "acc_unanswerable"]:
                    s[k] = None
            else:
                sc = score_of(df, "confidence" if mode == "plain" else "abstain")
            s["ap"] = float(average_precision_score(df.unans.values, sc))
            summ[f"{m}_{mode}"] = s
            rows.append((NAMES[m], {"plain": "plain", "abstain": "abstain", "selfassess": "self-assess."}[mode], s))
    if not rows:
        return
    SUMMARY["zero_shot"] = summ
    lines = [r"\begin{tabular}{llrrrrrrrrrrr}", r"\toprule",
             r"Model & Prompt & $n$ & VQA & Y/N & Num. & Other & Unans. & Abst.\% & P & R & F1 & AP \\", r"\midrule"]
    last = None
    for name, label, s in rows:
        nm = name if name != last else ""
        if last is not None and name != last:
            lines.append(r"\midrule")
        last = name
        lines.append(f"{nm} & {label} & {s['n']} & {pct(s['vqa_acc'])} & {pct(s['acc_yes/no'])} & {pct(s['acc_number'])} & "
                     f"{pct(s['acc_other'])} & {pct(s['acc_unanswerable'])} & {pct(s['abstain_rate'])} & "
                     f"{f3(s['abst_precision'],2)} & {f3(s['abst_recall'],2)} & {f3(s['abst_f1'],2)} & {f3(s['ap'],2)} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "zero_shot.tex").write_text("\n".join(lines))


# --------------------------------------------------------------------------
# Table 2/3: detector
# --------------------------------------------------------------------------

DET_ROWS = [
    ("hand_only", "Hand-crafted statistics only", ""),
    ("clip_q_only", "CLIP question only", ""),
    ("clip_img", "CLIP image", ""),
    ("clip_img_q_linear", "CLIP image + question, linear", ""),
    ("clip_img_q", "CLIP image + question, MLP", ""),
    ("clip_img_q_inter", "\\quad + image$\\odot$question", ""),
    ("clip_img_q_hand", "\\quad + hand-crafted", ""),
    ("siglip_img", "SigLIP image", ""),
    ("siglip_img_q", "SigLIP image + question", ""),
    ("clip_siglip_img_q", "CLIP + SigLIP, image + question", ""),
]


def table_detector():
    lines = [r"\begin{tabular}{lrrrr}", r"\toprule",
             r"Detector input & AP & AUC & F1 & Flaw F1 \\", r"\midrule"]
    summ, any_row = {}, False
    for tag, label, _ in DET_ROWS:
        f = RESULTS / "detector" / f"{tag}.json"
        if not f.exists():
            continue
        any_row = True
        j = json.load(open(f))
        e, sm, sd = j["ensemble"], j["seed_mean"], j["seed_std"]
        summ[tag] = {"ensemble": {k: e[k] for k in ["unans_ap", "unans_auc", "unans_precision",
                                                     "unans_recall", "unans_f1", "unans_threshold",
                                                     "flaw_macro_f1", "flaw_macro_ap"]},
                     "seed_mean": sm, "seed_std": sd}
        lines.append(f"{label} & {f3(sm['unans_ap'])}$\\pm${f3(sd['unans_ap'])} & {f3(sm['unans_auc'])} & "
                     f"{f3(sm['unans_f1'])} & {f3(sm['flaw_macro_f1'])} \\\\")
    if any_row:
        lines += [r"\bottomrule", r"\end{tabular}"]
        (TAB / "detector.tex").write_text("\n".join(lines))
        SUMMARY["detector"] = summ


def fig_detector():
    det = SUMMARY.get("detector", {})
    order = [("clip_q_only", "question\nonly"), ("hand_only", "hand-\ncrafted"), ("clip_img", "image\nonly"),
             ("clip_img_q_linear", "image +\nquestion,\nlinear"), ("clip_img_q", "image +\nquestion,\nMLP")]
    items = [(lab, det[t]["seed_mean"]["unans_ap"], det[t]["seed_std"]["unans_ap"]) for t, lab in order if t in det]
    if not items:
        return
    fig, ax = plt.subplots(figsize=(3.3, 2.0))
    x = np.arange(len(items))
    ax.bar(x, [i[1] for i in items], yerr=[i[2] for i in items], color=COL["detector"], width=0.62, capsize=2)
    ax.axhline(0.321, color="#999999", lw=0.8, ls=":")
    for xi, it in zip(x, items):
        ax.text(xi, it[1] + 0.015, f"{it[1]:.2f}", ha="center", fontsize=6.5)
    ax.set_xticks(x)
    ax.set_xticklabels([i[0] for i in items], fontsize=6)
    ax.set_ylabel("average precision")
    ax.set_ylim(0, 0.95)
    fig.tight_layout()
    fig.savefig(FIGS / "detector_ablation.pdf")
    fig.savefig(FIGS / "detector_ablation.png", dpi=200)
    plt.close(fig)


def table_flaws(tag):
    f = RESULTS / "detector" / f"{tag}.json"
    if not f.exists():
        return
    j = json.load(open(f))["ensemble"]["flaws"]
    lines = [r"\begin{tabular}{lrrrr}", r"\toprule", r"Flaw & Prevalence & AP & P / R & F1 \\", r"\midrule"]
    for k in FLAWS + ["unrec"]:
        v = j[k]
        nm = FLAW_NAMES.get(k, "unrecognizable")
        lines.append(f"{nm} & {pct(v['prevalence'])} & {f3(v['ap'])} & "
                     f"{f3(v['precision'],2)} / {f3(v['recall'],2)} & {f3(v['f1'])} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "flaws.tex").write_text("\n".join(lines))
    SUMMARY["flaws"] = {k: j[k] for k in j}


def fig_flaws(tag):
    f = RESULTS / "detector" / f"{tag}.json"
    if not f.exists():
        return
    j = json.load(open(f))["ensemble"]["flaws"]
    keys = FLAWS + ["unrec"]
    fig, ax = plt.subplots(figsize=(3.3, 1.9))
    x = np.arange(len(keys))
    ax.bar(x - 0.2, [j[k]["prevalence"] for k in keys], 0.4, label="prevalence", color="#bbbbbb")
    ax.bar(x + 0.2, [j[k]["f1"] for k in keys], 0.4, label="detector F1", color=COL["detector"])
    ax.set_xticks(x)
    ax.set_xticklabels([FLAW_NAMES.get(k, "unrecog.") for k in keys], rotation=30, ha="right")
    ax.legend(frameon=False)
    ax.set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(FIGS / "flaw_f1.pdf")
    fig.savefig(FIGS / "flaw_f1.png", dpi=200)
    plt.close(fig)


# --------------------------------------------------------------------------
# System-level evaluation (gating)
# --------------------------------------------------------------------------

def detector_scores(tag, qids, split="val"):
    z = np.load(RESULTS / "detector" / f"{tag}_preds.npz")
    key_q, key_p = ("qids_val", "p_val") if split == "val" else ("qids_ho", "p_ho")
    idx = {q: i for i, q in enumerate(z[key_q])}
    return np.array([z[key_p][idx[q], 0] for q in qids])


def sys_acc(df, abstain_mask, gt):
    """Per-question VQA accuracy of the system that outputs 'unanswerable' where abstain_mask."""
    abs_acc = np.array([vqa_accuracy("unanswerable", gt[q]["human"]) for q in df.qid.values])
    return np.where(abstain_mask, abs_acc, df.acc.values), abs_acc


def matched(score, rate):
    """Abstain on the highest-scoring fraction `rate` of questions."""
    k = int(round(rate * len(score)))
    mask = np.zeros(len(score), bool)
    if k > 0:
        mask[np.argsort(-score, kind="stable")[:k]] = True
    return mask


def gate_row(name, df, abstain_mask, gt):
    a, _ = sys_acc(df, abstain_mask, gt)
    ans = ~abstain_mask
    p = prf(df.unans.values, abstain_mask)
    lo, hi = bootstrap_ci(a)
    return {
        "name": name, "n": int(len(df)), "vqa_acc": float(a.mean()), "ci": [lo, hi],
        "coverage": float(ans.mean()),
        "acc_answerable": float(a[df.unans.values == 0].mean()),
        # helpfulness: answerable questions only, abstention counted as a failure
        "acc_answerable_strict": float(np.where(abstain_mask, 0.0, df.acc.values)[df.unans.values == 0].mean()),
        "false_abstain": float(abstain_mask[df.unans.values == 0].mean()),
        "sel_acc": float(df.acc.values[ans].mean()) if ans.any() else float("nan"),
        "P": p["precision"], "R": p["recall"], "F1": p["f1"],
        "acc_by_type": {t: float(a[df.answer_type.values == t].mean()) for t in
                        ["yes/no", "number", "other", "unanswerable"]
                        if (df.answer_type.values == t).any()},
        "_per_item": a,
    }


def system_eval(vlm, det_tag, with_lora=False):
    """Combined-system comparison on the question subset of `vlm` (matched abstention rate)."""
    gt = gt_all()
    plain = load_if(run_path(vlm, "zs", "plain"))
    if plain is None or not (RESULTS / "detector" / f"{det_tag}_preds.npz").exists():
        return
    n = len(plain)
    if vlm in GPU_MODELS and n < N_VAL:
        return
    ab = load_if(run_path(vlm, "zs", "abstain"))
    if ab is not None and len(ab) != n:
        ab = None
    lora = load_if(run_path(vlm, "lora", "plain")) if with_lora else None
    choice = json.load(open(RESULTS / "selfassess_choice.json"))["chosen"] if (RESULTS / "selfassess_choice.json").exists() else None
    sa = load_if(run_path(vlm, "zs", choice)) if choice else None
    if vlm in GPU_MODELS and sa is not None and len(sa) != n:
        sa = None
    if lora is not None and len(lora) != n:
        lora = None
    tau = json.load(open(RESULTS / "detector" / f"{det_tag}.json"))["ensemble"]["unans_threshold"]

    s_det = detector_scores(det_tag, plain.qid.values)
    det_mask = s_det >= tau
    rate = float(det_mask.mean())
    rows, curves = [], {}
    rows.append(gate_row("Always answer (zero-shot VLM)", plain, np.zeros(n, bool), gt))
    rows.append(gate_row("Always abstain (trivial)", plain, np.ones(n, bool), gt))
    if ab is not None:
        ab_p = ab.set_index("qid").reindex(plain.qid.values)
        rows.append(gate_row("Prompt-only abstention", ab, ab.abstained.values.astype(bool), gt))
        curves["Abstain-prompt P(unans.)"] = (ab_p.lp_un.astype(float).pipe(_clean), COL["abstain"], ab)
    if sa is not None:
        sub = plain[plain.qid.isin(sa.qid)].reset_index(drop=True)
        s_sa = pd.Series(score_of(sa, "selfassess"), index=sa.qid.values).reindex(sub.qid.values).values
        r_sub = float((detector_scores(det_tag, sub.qid.values) >= tau).mean())
        nm = "VLM self-assessment (matched rate)" + ("" if len(sub) == n else f", $n={len(sub)}$")
        rows.append(gate_row(nm, sub, matched(s_sa, r_sub), gt))
        if len(sub) != n:  # reference row on the same questions
            rows.append(gate_row(f"Retake detector, same $n={len(sub)}$", sub,
                                 detector_scores(det_tag, sub.qid.values) >= tau, gt))
        curves["VLM self-assessment"] = (s_sa, COL["selfassess"], sub)
    s_conf = score_of(plain, "confidence")
    rows.append(gate_row("Answer-confidence (matched rate)", plain, matched(s_conf, rate), gt))
    curves["Answer confidence"] = (s_conf, COL["confidence"], plain)
    rows.append(gate_row("Retake detector + zero-shot VLM (ours)", plain, det_mask, gt))
    curves["Retake detector (ours)"] = (s_det, COL["detector"], plain)
    from scipy.stats import rankdata
    s_fuse = (rankdata(s_det) + rankdata(s_conf)) / (2.0 * n)
    rows.append(gate_row("Detector + confidence, rank mean (matched rate)", plain, matched(s_fuse, rate), gt))
    curves["Detector + confidence"] = (s_fuse, "#d62728", plain)
    if ab is not None and sa is not None and len(sa) == n:
        # fusion with the VLM's own abstention signals (parameter-free rank mean, matched rate):
        # does the detector still add information to a VLM that abstains reasonably well by itself?
        s_un = _clean(ab_p.lp_un.astype(float).values)
        s_sa_full = pd.Series(score_of(sa, "selfassess"), index=sa.qid.values).reindex(plain.qid.values).values
        s_vlm = (rankdata(s_un) + rankdata(s_sa_full)) / (2.0 * n)
        rows.append(gate_row("VLM P(unans.) + self-assessment, no detector (matched rate)", plain, matched(s_vlm, rate), gt))
        curves["VLM P(unans.) + self-assess."] = (s_vlm, "#7f7f7f", plain)
        s_dun = (rankdata(s_det) + rankdata(s_un)) / (2.0 * n)
        rows.append(gate_row("Detector + VLM P(unans.), rank mean (matched rate)", plain, matched(s_dun, rate), gt))
        curves["Detector + VLM P(unans.)"] = (s_dun, "#17becf", plain)
    if lora is not None:
        rows.append(gate_row("LoRA VLM (no detector)", lora, lora.abstained.values.astype(bool), gt))
        sl = detector_scores(det_tag, lora.qid.values)
        # (a) the system also abstains whenever the LoRA model itself abstains
        rows.append(gate_row("Retake detector + LoRA VLM, LoRA may also abstain", lora,
                             (sl >= tau) | lora.abstained.values.astype(bool), gt))
        # (b) the detector alone decides; where it passes a question that the LoRA model would
        #     have abstained on, the answer comes from forced decoding ("unanswerable" banned)
        forced = load_if(run_path(vlm, "lorabanun", "plain"))
        if forced is not None:
            f = forced.set_index("qid")
            lf = lora.copy()
            m = lf.qid.isin(f.index)
            lf.loc[m, "acc"] = f.loc[lf.loc[m, "qid"], "acc"].values
            lf.loc[m, "pred"] = f.loc[lf.loc[m, "qid"], "pred"].values
            lf["abstained"] = (lf.pred == "unanswerable").astype(int)
            rows.append(gate_row("Retake detector + LoRA VLM, forced answers (ours)", lf, sl >= tau, gt))
    rows.append(gate_row("Oracle gating (upper bound)", plain, plain.unans.values.astype(bool), gt))
    curves["Oracle"] = (plain.unans.values.astype(float) + 1e-6 * np.random.default_rng(0).random(n), COL["oracle"], plain)

    lines = [r"\begin{tabular}{lrrrrrrrr}", r"\toprule",
             r"System & VQA & Ans.\ acc. & Cov. & Sel.\ acc. & FAR & P & R & F1 \\", r"\midrule"]
    for r in rows:
        lines.append(f"{r['name']} & {pct(r['vqa_acc'])} & {pct(r['acc_answerable_strict'])} & {pct(r['coverage'])} & "
                     f"{pct(r['sel_acc'])} & {pct(r['false_abstain'])} & "
                     f"{f3(r['P'],2)} & {f3(r['R'],2)} & {f3(r['F1'],2)} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TAB / f"system_{vlm}.tex").write_text("\n".join(lines))

    base = rows[0]["_per_item"]
    paired = {}
    for r in rows[1:]:
        base_r = rows[0]["_per_item"]
        if r["n"] != len(base_r):
            continue
        d = r["_per_item"] - base_r
        paired[r["name"]] = {"diff": float(d.mean()), "ci": bootstrap_ci(d)}
    SUMMARY[f"system_{vlm}"] = {"n": n, "detector": det_tag, "tau": tau, "matched_rate": rate,
                                "rows": [{k: v for k, v in r.items() if k != "_per_item"} for r in rows],
                                "paired_vs_always_answer": paired}

    # abstention curves: (a) precision-recall, (b) accuracy on answered questions vs coverage
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.4))
    ao = plain.acc.values
    aps, aucs = {}, {}
    from sklearn.metrics import roc_auc_score
    for name, (sc, c, d) in curves.items():
        y = d.unans.values if len(d) == len(sc) else plain.unans.values
        if name != "Oracle":
            p_, r_, _ = precision_recall_curve(y, sc)
            aps[name] = float(average_precision_score(y, sc))
            aucs[name] = float(roc_auc_score(y, sc))
            axs[0].plot(r_, p_, color=c, lw=1.3, label=f"{name} (AP {aps[name]:.2f})")
        order = np.argsort(sc, kind="stable")
        nn_ = len(sc)
        ks = np.arange(1, nn_ + 1)
        sel = np.cumsum(d.acc.values[order]) / ks
        ls = "--" if name == "Oracle" else "-"
        if not name.startswith("Abstain-prompt"):
            axs[1].plot(ks / nn_, sel, color=c, lw=1.3, ls=ls, label=name)
    axs[0].axhline(plain.unans.mean(), color="#999999", lw=0.8, ls=":")
    axs[0].set_xlabel("recall (unanswerable)")
    axs[0].set_ylabel("precision (unanswerable)")
    axs[0].set_ylim(0, 1.02)
    axs[0].legend(frameon=False, loc="lower left", fontsize=6)
    axs[1].set_xlabel("coverage (fraction answered)")
    axs[1].set_ylabel("accuracy on answered questions")
    axs[1].set_xlim(0.05, 1.0)
    axs[1].set_ylim(0.2, 1.0)
    for a_ in axs:
        a_.grid(alpha=0.25, lw=0.4)
    fig.tight_layout()
    fig.savefig(FIGS / f"abstention_curves_{vlm}.pdf")
    fig.savefig(FIGS / f"abstention_curves_{vlm}.png", dpi=200)
    plt.close(fig)
    SUMMARY[f"system_{vlm}"]["abstention_ap"] = aps
    SUMMARY[f"system_{vlm}"]["abstention_auc"] = aucs
    # paired bootstrap of the AP difference between the detector and each other score
    rng = np.random.default_rng(0)
    diffs = {}
    for name, (sc, c, d) in curves.items():
        if name in ("Oracle", "Retake detector (ours)"):
            continue
        y = d.unans.values
        det_d = detector_scores(det_tag, d.qid.values)
        boots = rng.integers(0, len(d), size=(500, len(d)))
        dd = []
        for b in boots:
            if y[b].sum() == 0:
                continue
            dd.append(average_precision_score(y[b], det_d[b]) - average_precision_score(y[b], sc[b]))
        diffs[name] = {"mean": float(np.mean(dd)), "ci": [float(np.quantile(dd, 0.025)), float(np.quantile(dd, 0.975))]}
    SUMMARY[f"system_{vlm}"]["ap_diff_detector_minus"] = diffs


# --------------------------------------------------------------------------
# Table: cost
# --------------------------------------------------------------------------

def table_cost():
    rows = []
    for key, label in [("detector_zs", "Retake detector (CLIP ViT-B/16 + MLP)"),
                       ("smol500_zs", "SmolVLM-500M"), ("smol22_zs", "SmolVLM-2.2B (4-bit)"),
                       ("smol22_lora", "SmolVLM-2.2B (4-bit) + LoRA"),
                       ("qwen3b_zs", "Qwen2.5-VL-3B (4-bit)")]:
        f = RESULTS / "cost" / f"{key}.json"
        if f.exists():
            rows.append((label, json.load(open(f))))
    if not rows:
        return
    lines = [r"\begin{tabular}{lrrr}", r"\toprule", r"Component & Median (s) & P90 (s) & Peak mem. (GB) \\", r"\midrule"]
    for label, j in rows:
        pk = j.get("peak_gb")
        lines.append(f"{label} & {f3(j['median_s'],2)} & {f3(j['p90_s'],2)} & {f3(pk,1) if pk else '--'} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "cost.tex").write_text("\n".join(lines))
    SUMMARY["cost"] = {l: j for l, j in rows}


def table_midterm():
    """Compact one-page versions of the baseline and detector tables."""
    zs = SUMMARY.get("zero_shot", {})
    if zs:
        lines = [r"\begin{tabular}{llrrrrrr}", r"\toprule",
                 r"Model & Prompt & $n$ & VQA acc. & Abst.\% & P & R & F1 \\", r"\midrule"]
        last = None
        for key, s_ in zs.items():
            m, mode = key.rsplit("_", 1)
            if mode == "selfassess":
                continue
            if last is not None and m != last:
                lines.append(r"\midrule")
            nm = NAMES[m] if m != last else ""
            last = m
            lines.append(f"{nm} & {mode} & {s_['n']} & {pct(s_['vqa_acc'])} & {pct(s_['abstain_rate'])} & "
                         f"{f3(s_['abst_precision'],2)} & {f3(s_['abst_recall'],2)} & {f3(s_['abst_f1'],2)} \\\\")
        lines += [r"\bottomrule", r"\end{tabular}"]
        (TAB / "midterm_baselines.tex").write_text("\n".join(lines))
    det = SUMMARY.get("detector", {})
    rows = [("clip_q_only", "CLIP question only"), ("hand_only", "Hand-crafted statistics"),
            ("clip_img", "CLIP image only"), ("clip_img_q", "CLIP image + question")]
    lines = [r"\begin{tabular}{lrrrr}", r"\toprule", r"Detector input & AP & AUC & F1 & Flaw F1 \\", r"\midrule"]
    for tag, label in rows:
        if tag in det:
            m = det[tag]["seed_mean"]
            lines.append(f"{label} & {f3(m['unans_ap'])} & {f3(m['unans_auc'])} & {f3(m['unans_f1'])} & {f3(m['flaw_macro_f1'])} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "midterm_detector.tex").write_text("\n".join(lines))


def table_final():
    """Compact tables for the 4-page final report."""
    zs = SUMMARY.get("zero_shot", {})
    lines = [r"\begin{tabular}{@{}lr@{\hspace{5pt}}rrr@{\hspace{7pt}}rrrrrr@{\hspace{7pt}}r@{}}", r"\toprule",
             r" & & \multicolumn{3}{c}{plain prompt} & \multicolumn{6}{c}{abstain prompt} & self \\",
             r"\cmidrule(lr){3-5}\cmidrule(lr){6-11}\cmidrule(l){12-12}",
             r"Model & $n$ & VQA & Abst.\% & R & VQA & Abst.\% & P & R & F1 & AP & AP \\", r"\midrule"]
    for m in ZS_MODELS:
        pl, ab, sa = zs.get(f"{m}_plain"), zs.get(f"{m}_abstain"), zs.get(f"{m}_selfassess")
        if pl is None:
            continue
        if m == "qwen25vl3b":
            lines.append(r"\midrule")
        a = ab or {}
        g = lambda d, k, f: f(d[k]) if d and d.get(k) is not None else "--"
        lines.append(f"{NAMES[m]} & {pl['n']} & {pct(pl['vqa_acc'])} & {pct(pl['abstain_rate'])} & {f3(pl['abst_recall'],2)} & "
                     f"{g(a,'vqa_acc',pct)} & {g(a,'abstain_rate',pct)} & {g(a,'abst_precision',lambda x: f3(x,2))} & "
                     f"{g(a,'abst_recall',lambda x: f3(x,2))} & {g(a,'abst_f1',lambda x: f3(x,2))} & {g(a,'ap',lambda x: f3(x,2))} & "
                     f"{g(sa,'ap',lambda x: f3(x,2))} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "zs_final.tex").write_text("\n".join(lines))

    models = [m for m in ["qwen25vl3b", "qwen3vl4b"] if f"system_{m}" in SUMMARY]
    if not models:
        return
    order = [("Always answer (zero-shot VLM)", "Always answer"),
             ("Prompt-only abstention", "Abstain prompt (own)"),
             ("Answer-confidence (matched rate)", "Answer confidence"),
             ("VLM self-assessment (matched rate)", "VLM self-assessment"),
             ("VLM P(unans.) + self-assessment, no detector (matched rate)", "P(unans.) + self-assess."),
             ("Retake detector + zero-shot VLM (ours)", "Retake detector (ours)"),
             ("Detector + VLM P(unans.), rank mean (matched rate)", "Det.\\ + P(unans.) (ours)"),
             ("LoRA VLM (no detector)", "LoRA VLM alone (own)"),
             ("Retake detector + LoRA VLM, forced answers (ours)", "Det.\\ + LoRA, forced (ours)"),
             ("Oracle gating (upper bound)", "Oracle gate")]
    rowsby = {m: {r["name"]: r for r in SUMMARY[f"system_{m}"]["rows"]} for m in models}
    cols = "".join(r"@{\hspace{5pt}}rrrr" for _ in models)
    lines = [r"\begin{tabular}{@{}l" + cols + "@{}}", r"\toprule",
             " & " + " & ".join(r"\multicolumn{4}{c}{" + NAMES[m] + "}" for m in models) + r" \\",
             "".join(r"\cmidrule(l){%d-%d}" % (2 + 4 * i, 5 + 4 * i) for i in range(len(models))),
             "Gate & " + " & ".join(["VQA & Ans. & FAR & F1"] * len(models)) + r" \\", r"\midrule"]
    for key, label in order:
        cells, hit = [], False
        for m in models:
            r = rowsby[m].get(key)
            if r is None:
                cells.append("-- & -- & -- & --")
            else:
                hit = True
                cells.append(f"{pct(r['vqa_acc'])} & {pct(r['acc_answerable_strict'])} & {pct(r['false_abstain'])} & {f3(r['F1'],2)}")
        if hit:
            if key.startswith("Oracle") or key.startswith("LoRA VLM"):
                lines.append(r"\midrule")
            lines.append(f"{label} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "system_final.tex").write_text("\n".join(lines))


def main():
    table_zero_shot(1000)
    table_detector()
    best = sys.argv[1] if len(sys.argv) > 1 else "clip_img_q"
    fig_detector()
    table_flaws(best)
    fig_flaws(best)
    system_eval("qwen3b", best)
    system_eval("smol22", best, with_lora=True)
    for m in ["qwen25vl3b", "qwen3vl2b", "qwen3vl8b"]:
        system_eval(m, best)
    system_eval("qwen3vl4b", best, with_lora=True)
    table_cost()
    table_midterm()
    table_final()
    json.dump(SUMMARY, open(RESULTS / "summary.json", "w"), indent=1, default=float)
    print("wrote tables:", sorted(p.name for p in TAB.glob("*.tex")))


if __name__ == "__main__":
    main()
