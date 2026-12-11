"""Qualitative examples: detector output, retake instruction and VLM answer.

The six validation questions were selected by inspecting detector outcome
categories (true flag with a given top flaw, correct pass-through, false
abstention, miss) among the first 600 validation questions and screening the
photographs for personal content.
"""
from __future__ import annotations

import json
import sys
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CACHE, FIGS, FLAW_NAMES, RESULTS, majority_answer  # noqa: E402
from evallib import gt_all, load_run  # noqa: E402
from retake import TEMPLATES, instructions  # noqa: E402

PICKS = [("val_3682", "blur"), ("val_2086", "dark"), ("val_3635", "framing"),
         ("val_1679", "pass"), ("val_2977", "false abstention"), ("val_4009", "miss")]


def main(det="clip_img_q", vlm_run="qwen3b_zs_plain_val.jsonl"):
    z = np.load(RESULTS / "detector" / f"{det}_preds.npz")
    j = json.load(open(RESULTS / "detector" / f"{det}.json"))["ensemble"]
    th = {k: v["threshold"] for k, v in j["flaws"].items()}
    tau = j["unans_threshold"]
    idx = {q: i for i, q in enumerate(z["qids_val"])}
    flags = instructions(z["p_val"], th, tau)
    gt = gt_all()
    vlm = {}
    f = RESULTS / "vlm" / vlm_run
    if f.exists():
        d = load_run(f)
        vlm = dict(zip(d.qid, d.pred))
    fig, axs = plt.subplots(1, 6, figsize=(7.2, 2.35))
    short = {"BLR": "blur", "BRT": "too bright / glare", "DRK": "too dark", "FRM": "framing (cut off)",
             "OBS": "obstruction", "ROT": "rotation", "unrec": "unrecognizable"}
    for n, (ax, (q, tag)) in enumerate(zip(axs.ravel(), PICKS)):
        d = gt[q]
        k = idx[q]
        p = float(z["p_val"][k, 0])
        im = Image.open(CACHE / "img512" / "val" / d["image"]).convert("RGB")
        ax.imshow(im)
        ax.axis("off")
        fl = flags[k]
        crowd = majority_answer(d["human"])
        out = f"retake: {short[fl[0]]}" if fl else f"answer: {vlm.get(q, '--')}"
        lines = [f"({chr(97+n)}) P = {p:.2f}"] + textwrap.wrap(out, 19) + textwrap.wrap(f"crowd: {crowd}", 19)
        ax.set_title("\n".join(lines), fontsize=5.8, loc="left", pad=2)
    fig.tight_layout(w_pad=0.3)
    fig.savefig(FIGS / "examples.pdf")
    fig.savefig(FIGS / "examples.png", dpi=200)
    print("saved examples; flags:", [flags[idx[q]] for q, _ in PICKS])


if __name__ == "__main__":
    main()
