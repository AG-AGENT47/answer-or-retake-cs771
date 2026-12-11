"""LoRA fine-tuning of a Qwen-VL model with transformers + PEFT (GPU counterpart of train_lora.py).

Training targets are built exactly as in make_lora_data.py: the VizWiz training question with the
"plain" short-answer instruction, and the majority human answer (``unanswerable`` kept as a target).
Questions come from the 90% training part of the train split; the 10% held-out part supplies the
validation-loss questions and is never trained on.  The loss covers only the answer tokens
(and the end-of-turn token), and attention is causal (standard HF causal-LM forward).

Usage:
  python src/train_lora_hf.py --model qwen3vl4b --n 8000 --out runs/lora_qwen3vl4b
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CACHE, load_vqa, majority_answer, split_train_holdout  # noqa: E402
from run_vlm_hf import MODELS, SHORT  # noqa: E402

TARGETS = r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"


def examples(idx, data):
    return [{"image": CACHE / "img512" / "train" / data[i]["image"],
             "q": f"{data[i]['question']}\n{SHORT}",
             "a": majority_answer(data[i]["human"])} for i in idx]


def collate(batch, processor):
    tok = processor.tokenizer
    full, prompt, imgs = [], [], []
    for ex in batch:
        user = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": ex["q"]}]}]
        p = processor.apply_chat_template(user, add_generation_prompt=True, tokenize=False)
        prompt.append(p)
        full.append(p + ex["a"] + "<|im_end|>")
        imgs.append(Image.open(ex["image"]).convert("RGB"))
    tok.padding_side = "right"
    enc = processor(text=full, images=imgs, padding=True, return_tensors="pt")
    plen = [len(x) for x in processor(text=prompt, images=imgs, padding=False)["input_ids"]]
    labels = enc["input_ids"].clone()
    labels[enc["attention_mask"] == 0] = -100
    for i, n in enumerate(plen):
        labels[i, :n] = -100
    enc["labels"] = labels
    return enc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen3vl4b", choices=list(MODELS))
    ap.add_argument("--n", type=int, default=8000)
    ap.add_argument("--n-valid", type=int, default=200)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--eval-every", type=int, default=100, help="optimizer steps")
    ap.add_argument("--max-pixels", type=int, default=512 * 512)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForImageTextToText, AutoProcessor, get_cosine_schedule_with_warmup

    torch.manual_seed(0); random.seed(0)
    data = load_vqa("train")
    tr_idx, ho_idx = split_train_holdout(len(data))
    rng = np.random.default_rng(1)                      # same draw as make_lora_data.py
    train = examples(rng.permutation(tr_idx)[: a.n], data)
    valid = examples(rng.permutation(ho_idx)[: a.n_valid], data)
    print(f"train {len(train)}  valid {len(valid)}  unanswerable share "
          f"{np.mean([e['a'] == 'unanswerable' for e in train]):.3f}", flush=True)

    path = MODELS[a.model]
    processor = AutoProcessor.from_pretrained(path, max_pixels=a.max_pixels)
    model = AutoModelForImageTextToText.from_pretrained(path, dtype=torch.bfloat16, device_map="cuda",
                                                        attn_implementation="sdpa")
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=a.alpha, lora_dropout=a.dropout,
                                             target_modules=TARGETS, task_type="CAUSAL_LM"))
    model.print_trainable_parameters()

    steps = math.ceil(len(train) / (a.bs * a.accum))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.0)
    sched = get_cosine_schedule_with_warmup(opt, max(1, steps // 20), steps)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    log = open(out / "train_log.jsonl", "w")

    @torch.no_grad()
    def val_loss():
        model.eval(); tot, cnt = 0.0, 0
        for b in range(0, len(valid), a.bs):
            enc = collate(valid[b:b + a.bs], processor).to("cuda")
            n = int((enc["labels"] != -100).sum())
            tot += float(model(**enc).loss) * n; cnt += n
        model.train(); return tot / cnt

    best = val_loss(); print(f"step 0 val_loss {best:.4f}", flush=True)
    log.write(json.dumps({"step": 0, "val_loss": best}) + "\n")
    model.train(); random.shuffle(train); t0 = time.time(); step = 0; run = []
    for b in range(0, len(train), a.bs):
        enc = collate(train[b:b + a.bs], processor).to("cuda")
        loss = model(**enc).loss / a.accum
        loss.backward(); run.append(float(loss) * a.accum)
        if (b // a.bs + 1) % a.accum == 0 or b + a.bs >= len(train):
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True); step += 1
            rec = {"step": step, "train_loss": float(np.mean(run)), "lr": sched.get_last_lr()[0],
                   "elapsed_min": (time.time() - t0) / 60}
            run = []
            if step % a.eval_every == 0 or step == steps:
                rec["val_loss"] = val_loss()
                if rec["val_loss"] < best:
                    best = rec["val_loss"]; model.save_pretrained(out)
                    rec["saved"] = True
            log.write(json.dumps(rec) + "\n"); log.flush()
            if step % 10 == 0 or "val_loss" in rec:
                print(json.dumps(rec), f"eta {(steps-step)*(time.time()-t0)/step/60:.1f} min", flush=True)
    model.save_pretrained(out / "last")
    print("done; best val_loss", best, flush=True)


if __name__ == "__main__":
    main()
