"""Map detector outputs to retake instructions and score their agreement with the
crowd-sourced image-quality annotations.

Decision rule
  1. If P(unanswerable) < tau, no feedback is given (the VLM answer is returned).
  2. Otherwise the flaws whose probability exceeds their own threshold (chosen on
     held-out data) are listed in decreasing order of p / threshold; if none
     exceeds its threshold, the single flaw with the largest p / threshold is
     reported.  The instruction addresses the first (most confident) entry; if
     that entry is "unrecognizable", the generic aiming instruction is used.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import FLAWS, RESULTS, load_iq, load_vqa  # noqa: E402

TEMPLATES = {
    "BLR": "The photo is blurry. Hold the phone steady, let it focus, and take it again.",
    "BRT": "The photo is too bright or has glare. Move away from direct light and retake it.",
    "DRK": "The photo is too dark. Turn on a light or the flash and retake it.",
    "FRM": "The item is cut off or too far away. Move the camera back until the whole item is visible.",
    "OBS": "Something is blocking the view. Move your finger or any cover away from the lens.",
    "ROT": "The photo is rotated. Hold the phone upright and retake it.",
    "unrec": "I cannot tell what the photo shows. Point the camera at the item you are asking about and retake it.",
}


def instructions(p: np.ndarray, thresholds: dict[str, float], tau: float) -> list[list[str]]:
    """p: (n, 8) detector probabilities in the order [unans] + FLAWS + [unrec]."""
    keys = FLAWS + ["unrec"]
    out = []
    for row in p:
        if row[0] < tau:
            out.append([])
            continue
        rel = {k: row[j] / max(thresholds[k], 1e-6) for j, k in enumerate(keys, start=1)}
        flags = sorted([k for j, k in enumerate(keys, start=1) if row[j] >= thresholds[k]],
                       key=lambda k: -rel[k])
        if not flags:
            flags = [max(rel, key=rel.get)]
        out.append(flags)
    return out


def agreement(val_qids, p_val, flags_per_q, split="val"):
    """Fraction of flagged, truly unanswerable questions whose reported flaw is
    among the flaws the crowd marked (>=3 of 5 workers), plus the share of those
    questions for which the crowd marked any flaw at all."""
    gt = {d["qid"]: d for d in load_vqa(split)}
    iq = {d["image"]: d for d in load_iq(split)}
    hit = hit_top = total = any_flaw = 0
    for q, flags in zip(val_qids, flags_per_q):
        d = gt[q]
        if not flags or d["answerable"] == 1:
            continue
        crowd = iq.get(d["image"])
        if crowd is None:
            continue
        marked = {k for k in FLAWS if crowd["flaws"][k] >= 3}
        if crowd["unrecognizable"] >= 3:
            marked.add("unrec")
        total += 1
        any_flaw += bool(marked)
        hit += bool(marked & set(flags))
        hit_top += flags[0] in marked
    return {"n": total, "agree_top1": hit_top / max(total, 1), "agree_any": hit / max(total, 1),
            "crowd_flaw_share": any_flaw / max(total, 1)}


def run(tag: str, tau: float | None = None):
    z = np.load(RESULTS / "detector" / f"{tag}_preds.npz")
    j = json.load(open(RESULTS / "detector" / f"{tag}.json"))
    th = {k: v["threshold"] for k, v in j["ensemble"]["flaws"].items()}
    tau = tau if tau is not None else j["ensemble"]["unans_threshold"]
    flags = instructions(z["p_val"], th, tau)
    res = agreement(z["qids_val"], z["p_val"], flags)
    res.update({"tau": tau, "flagged": int(sum(bool(f) for f in flags))})
    # random-flaw reference: flag drawn from the empirical flaw prior
    rng = np.random.default_rng(0)
    prior = np.array([v["prevalence"] for k, v in j["ensemble"]["flaws"].items() if k != "unrec"])
    ks = FLAWS
    rand = [[ks[int(rng.choice(len(ks), p=prior / prior.sum()))]] if f else [] for f in flags]
    r = agreement(z["qids_val"], z["p_val"], rand)
    res["random_reference_top1"] = r["agree_top1"]
    json.dump(res, open(RESULTS / "detector" / f"{tag}_retake_agreement.json", "w"), indent=1)
    return res, flags


if __name__ == "__main__":
    print(run(sys.argv[1] if len(sys.argv) > 1 else "clip_img_q")[0])
