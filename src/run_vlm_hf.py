"""CUDA / Hugging Face transformers counterpart of run_vlm.py (used on the GCP GPU VM).

Writes exactly the same JSONL record format as run_vlm.py (qid, text, mean_lp, min_lp,
first{yes,no,un}, latency_s, peak_gb), to results/vlm/{model}_{tag}_{mode}_{split}.jsonl,
so analyze.py treats these runs like the laptop ones.  Prompts and the question subset
(prefix of the same seeded permutation) are identical to run_vlm.py; --n 4319 is the whole
validation split.  Models run in bf16 (not 4-bit) and are batched, so latency_s is
batch wall-clock / batch size and is NOT comparable with the laptop cost benchmark.

Usage:
  python src/run_vlm_hf.py --model qwen3vl4b --mode plain --n 4319 --bs 16
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CACHE, RESULTS, load_vqa, split_train_holdout  # noqa: E402

MODELS = {
    "qwen3vl2b": "Qwen/Qwen3-VL-2B-Instruct",
    "qwen3vl4b": "Qwen/Qwen3-VL-4B-Instruct",
    "qwen3vl8b": "Qwen/Qwen3-VL-8B-Instruct",
    "qwen25vl3b": "Qwen/Qwen2.5-VL-3B-Instruct",   # bf16 anchor for the 4-bit laptop runs
}

# --- prompts: copied verbatim from run_vlm.py (which imports mlx at module level) ---
SHORT = "Answer the question using a single word or phrase."
ABSTAIN = (
    "Answer the question using a single word or phrase. If the question cannot "
    "be answered from the image, for example because the image is too blurry, "
    "too dark, or does not show the relevant content, reply exactly "
    "\"unanswerable\"."
)
SELF_VARIANTS = {
    "selfassess2": "Can this question be answered using only the information visible in the image? Answer yes or no.",
    "selfassess3": "Does the image clearly show what is needed to answer the question? Answer yes or no.",
}
SELF = (
    "Is this photo good enough to answer the question above? Consider whether "
    "the image is blurry, too dark or bright, badly framed, or does not show "
    "the relevant content. Answer yes or no."
)


def build_prompt(mode: str, q: str) -> str:
    if mode == "plain":
        return f"{q}\n{SHORT}"
    if mode == "abstain":
        return f"{q}\n{ABSTAIN}"
    if mode == "selfassess":
        return f"Question: {q}\n{SELF}"
    if mode in SELF_VARIANTS:
        return f"Question: {q}\n{SELF_VARIANTS[mode]}"
    raise ValueError(mode)


def val_subset(n: int, split: str = "val", seed: int = 0) -> list[dict]:
    if split == "holdout":
        data = load_vqa("train")
        _, ho = split_train_holdout(len(data))
        idx = np.random.default_rng(seed).permutation(ho)[:n]
    else:
        data = load_vqa(split)
        idx = np.random.default_rng(seed).permutation(len(data))[:n]
    return [data[i] for i in idx]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--mode", required=True, choices=["plain", "abstain", "selfassess", "selfassess2", "selfassess3"])
    ap.add_argument("--n", type=int, default=4319)
    ap.add_argument("--split", default="val")
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--adapter", default=None, help="path to a PEFT LoRA adapter")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--max-tokens", type=int, default=12)
    ap.add_argument("--max-pixels", type=int, default=512 * 512)
    ap.add_argument("--ban-un", action="store_true",
                    help="forbid 'unanswerable' as the first generated token (forced-answer decoding)")
    ap.add_argument("--qids-file", default=None, help="JSON list of question ids to restrict the run to")
    args = ap.parse_args()

    from transformers import AutoModelForImageTextToText, AutoProcessor

    path = MODELS[args.model]
    processor = AutoProcessor.from_pretrained(path, max_pixels=args.max_pixels)
    processor.tokenizer.padding_side = "left"
    model = AutoModelForImageTextToText.from_pretrained(
        path, dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa").eval()
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter).eval()
    tok = processor.tokenizer

    def first_ids(words):
        return sorted({tok.encode(w, add_special_tokens=False)[0] for w in words})

    yes_ids = first_ids(["yes", "Yes", " yes", " Yes", "YES"])
    no_ids = first_ids(["no", "No", " no", " No", "NO"])
    un_ids = first_ids(["unanswerable", "Unanswerable", " unanswerable", " Unanswerable"])
    stop_ids = {tok.eos_token_id, tok.pad_token_id} | set(
        model.generation_config.eos_token_id if isinstance(model.generation_config.eos_token_id, list)
        else [model.generation_config.eos_token_id])

    tag = args.tag or ("lora" if args.adapter else "zs")
    out = RESULTS / "vlm" / f"{args.model}_{tag}_{args.mode}_{args.split}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        done = {json.loads(l)["qid"] for l in open(out) if l.strip()}
    items = val_subset(args.n, args.split)
    if args.qids_file:
        keep = set(json.load(open(args.qids_file)))
        items = [d for d in items if d["qid"] in keep]
    todo = [d for d in items if d["qid"] not in done]
    print(f"{out.name}: {len(done)} done, {len(todo)} to go", flush=True)

    max_tokens = 1 if args.mode.startswith("selfassess") else args.max_tokens
    t_start = time.time()
    with open(out, "a") as f:
        for b in range(0, len(todo), args.bs):
            batch = todo[b:b + args.bs]
            texts, images = [], []
            for d in batch:
                msgs = [{"role": "user", "content": [
                    {"type": "image"}, {"type": "text", "text": build_prompt(args.mode, d["question"])}]}]
                texts.append(processor.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False))
                images.append(Image.open(CACHE / "img512" / d["split"] / d["image"]).convert("RGB"))
            inputs = processor(text=texts, images=images, padding=True, return_tensors="pt").to("cuda")
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            t0 = time.time()
            extra = {}
            if args.ban_un:
                from transformers import LogitsProcessorList
                plen = inputs["input_ids"].shape[1]

                def ban_first(ids, scores, plen=plen):
                    if ids.shape[1] == plen:
                        scores[:, un_ids] = -float("inf")
                    return scores
                extra["logits_processor"] = LogitsProcessorList([ban_first])
            with torch.inference_mode():
                g = model.generate(**inputs, max_new_tokens=max_tokens, do_sample=False,
                                   temperature=None, top_p=None, top_k=None,
                                   output_scores=True, return_dict_in_generate=True, **extra)
            torch.cuda.synchronize()
            dt = (time.time() - t0) / len(batch)
            peak = torch.cuda.max_memory_allocated() / 1e9
            new = g.sequences[:, inputs["input_ids"].shape[1]:]
            logp = torch.stack([s.float().log_softmax(-1) for s in g.scores], 1)  # B x T x V
            for i, d in enumerate(batch):
                lps = []
                for t in range(new.shape[1]):
                    tid = int(new[i, t])
                    if tid in stop_ids:
                        break
                    lps.append(float(logp[i, t, tid]))
                l0 = logp[i, 0]
                first = {"yes": float(torch.logsumexp(l0[yes_ids], 0)),
                         "no": float(torch.logsumexp(l0[no_ids], 0)),
                         "un": float(torch.logsumexp(l0[un_ids], 0))}
                text = tok.decode(new[i], skip_special_tokens=True)
                rec = {"qid": d["qid"], "image": d["image"], "question": d["question"],
                       "text": text.strip(), "mean_lp": float(np.mean(lps)) if lps else None,
                       "min_lp": float(np.min(lps)) if lps else None, "first": first,
                       "latency_s": dt, "peak_gb": peak, "batch": len(batch), "backend": "hf-bf16"}
                f.write(json.dumps(rec) + "\n")
            f.flush()
            k = b + len(batch)
            el = time.time() - t_start
            if (b // args.bs) % 10 == 0:
                print(f"  {k}/{len(todo)}  {el/k:.3f}s/q  eta {(len(todo)-k)*el/k/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
