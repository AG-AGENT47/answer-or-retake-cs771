"""Choose the self-assessment prompt by average precision on held-out train questions."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RESULTS, average_precision
from evallib import gt_all

gt = gt_all()
res = {}
for mode in ["selfassess", "selfassess2"]:
    f = RESULTS / "vlm" / f"qwen3b_zs_{mode}_holdout.jsonl"
    rows = [json.loads(l) for l in open(f)]
    y = np.array([1 - gt[r["qid"]]["answerable"] for r in rows])
    s = np.array([r["first"]["no"] - r["first"]["yes"] for r in rows], dtype=float)
    fin = np.isfinite(s)  # log-probabilities can underflow to -inf; clip them to the finite range
    s = np.clip(np.where(np.isnan(s), np.median(s[fin]), s), s[fin].min(), s[fin].max())
    res[mode] = average_precision(y, s)
best = max(res, key=res.get)
json.dump({"holdout_ap": res, "chosen": best}, open(RESULTS / "selfassess_choice.json", "w"), indent=1)
print(best)
