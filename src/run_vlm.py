"""Run a small vision-language model on VizWiz-VQA validation questions.

Three prompting regimes are supported:

  plain       short-answer prompt, no mention of abstention
  abstain     the same prompt, plus an instruction to reply "unanswerable"
              when the image does not contain the information needed
  selfassess  the model is asked whether the photo is sufficient to answer the
              question; the log-odds of "no" vs "yes" on the first generated
              token serve as a continuous unanswerability score

For every query we log the decoded answer, the mean token log-probability
(a confidence proxy), wall-clock latency and peak accelerator memory.  Output
is appended to a JSONL file so that runs can be interrupted and resumed.

Usage:
  python src/run_vlm.py --model qwen3b --mode plain --n 1000
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CACHE, RESULTS, load_vqa, split_train_holdout  # noqa: E402

MODELS = {
    "qwen3b": "mlx-community/Qwen2.5-VL-3B-Instruct-4bit",
    "smol22": "mlx-community/SmolVLM-Instruct-4bit",
    "smol500": "mlx-community/SmolVLM-500M-Instruct-bf16",
}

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
    """Fixed random subset (nested: the first n of one permutation).

    split == "holdout" draws from the 10% of the train split that is never used
    for training (detector / LoRA) and is used for prompt and threshold selection.
    """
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
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--split", default="val")
    ap.add_argument("--adapter", default=None, help="path to LoRA adapter")
    ap.add_argument("--tag", default=None, help="suffix for output file")
    ap.add_argument("--max-tokens", type=int, default=12)
    ap.add_argument("--smol-edge", type=int, default=None, help="override SmolVLM tile size")
    ap.add_argument("--ban-un", action="store_true",
                    help="forbid 'unanswerable' as the first generated token (forced-answer decoding)")
    ap.add_argument("--qids-file", default=None, help="JSON list of question ids to restrict the run to")
    args = ap.parse_args()

    from mlx_vlm import load, stream_generate
    from mlx_vlm.prompt_utils import apply_chat_template
    from mlx_vlm.utils import load_config

    path = MODELS[args.model]
    model, processor = load(path, adapter_path=args.adapter) if args.adapter else load(path)
    config = load_config(path)
    if args.model.startswith("smol"):
        # Single-tile setting (no image splitting) at 384 px, the native tile of SmolVLM-2.2B;
        # the default tiled setting costs roughly ten times more prompt tokens.
        edge = args.smol_edge or 384
        processor.image_processor.size = {"longest_edge": edge}
    tok =processor.tokenizer if hasattr(processor, "tokenizer") else processor

    def first_ids(words):
        ids = set()
        for w in words:
            t = tok.encode(w, add_special_tokens=False)
            if t:
                ids.add(int(t[0]))
        return sorted(ids)

    yes_ids = first_ids(["yes", "Yes", " yes", " Yes", "YES"])
    no_ids = first_ids(["no", "No", " no", " No", "NO"])
    un_ids = first_ids(["unanswerable", "Unanswerable", " unanswerable", " Unanswerable"])

    tag = args.tag or ("lora" if args.adapter else "zs")
    out_dir = RESULTS / "vlm"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{args.model}_{tag}_{args.mode}_{args.split}.jsonl"
    done = set()
    if out.exists():
        with open(out) as f:
            done = {json.loads(l)["qid"] for l in f if l.strip()}

    items = val_subset(args.n, args.split)
    if args.qids_file:
        keep = set(json.load(open(args.qids_file)))
        items = [d for d in items if d["qid"] in keep]
    todo = [d for d in items if d["qid"] not in done]
    print(f"{out.name}: {len(done)} done, {len(todo)} to go", flush=True)

    max_tokens = 1 if args.mode.startswith("selfassess") else args.max_tokens
    t_start = time.time()
    with open(out, "a") as f:
        for k, d in enumerate(todo):
            img = str(CACHE / "img512" / d["split"] / d["image"])
            prompt = apply_chat_template(processor, config, build_prompt(args.mode, d["question"]), num_images=1)
            mx.reset_peak_memory()
            t0 = time.time()
            text, lps, first = "", [], None
            extra = {}
            if args.ban_un:
                state = {"start": None}

                def ban_first(tokens, logits, state=state):
                    # penalise the opening tokens of "unanswerable" on the first generation step only
                    if state["start"] is None:
                        state["start"] = tokens.shape[-1]
                    if tokens.shape[-1] == state["start"]:
                        logits[..., un_ids] = -1e9
                    return logits

                extra["logits_processors"] = [ban_first]
            for r in stream_generate(model, processor, prompt, image=img,
                                     max_tokens=max_tokens, temperature=0.0, **extra):
                text += r.text
                lp = r.logprobs
                if lp is not None and r.token is not None:
                    lps.append(float(lp[int(r.token)]))
                    if first is None:
                        arr = np.array(lp.astype(mx.float32)) if hasattr(lp, "astype") else np.array(lp)
                        first = {
                            "yes": float(np.logaddexp.reduce(arr[yes_ids])),
                            "no": float(np.logaddexp.reduce(arr[no_ids])),
                            "un": float(np.logaddexp.reduce(arr[un_ids])),
                        }
                peak = float(r.peak_memory)
            dt = time.time() - t0
            rec = {
                "qid": d["qid"], "image": d["image"], "question": d["question"],
                "text": text.strip(), "mean_lp": float(np.mean(lps)) if lps else None,
                "min_lp": float(np.min(lps)) if lps else None,
                "first": first, "latency_s": dt, "peak_gb": peak,
            }
            f.write(json.dumps(rec) + "\n")
            f.flush()
            if (k + 1) % 25 == 0:
                el = time.time() - t_start
                print(f"  {k+1}/{len(todo)}  {el/(k+1):.2f}s/q  eta {(len(todo)-k-1)*el/(k+1)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
