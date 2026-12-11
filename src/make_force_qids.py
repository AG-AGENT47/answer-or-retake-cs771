"""List the validation questions on which the LoRA model abstains although the detector lets the
question through; these are re-decoded with 'unanswerable' suppressed (src/run_vlm.py or src/run_vlm_hf.py --ban-un).
Usage: python src/make_force_qids.py [smol22|qwen3vl4b]"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze import detector_scores  # noqa: E402
from common import RESULTS  # noqa: E402
from evallib import load_run  # noqa: E402

model = sys.argv[1] if len(sys.argv) > 1 else "smol22"
lora = load_run(RESULTS / "vlm" / f"{model}_lora_plain_val.jsonl")
tau = json.load(open(RESULTS / "detector" / "clip_img_q.json"))["ensemble"]["unans_threshold"]
score = detector_scores("clip_img_q", lora.qid.values)
qids = lora.qid.values[lora.abstained.values.astype(bool) & (score < tau)].tolist()
json.dump(qids, open(RESULTS / "vlm" / f"force_qids_{model}.json", "w"))
print(len(qids), "questions")
