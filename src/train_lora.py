"""QLoRA fine-tuning of SmolVLM (4-bit base) on VizWiz answers, written for MLX.

Why a custom loop: the stock `mlx_vlm.train` SFT path hands the padded 2-D
attention mask to SmolVLM's language model as its attention mask, which removes
causality and lets the model read the answer it is predicting (training loss
~1e-3, token accuracy 1.0 on held-out questions).  Here the language model
builds its own causal mask (mask=None; batch size 1, so there is no padding),
and the loss is a cross-entropy over the answer tokens only.

Usage:
  python src/train_lora.py --model runs/models/smol22_384 --data data/lora2k \
      --out runs/lora_smol22 --iters 1200
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_flatten, tree_map
from mlx_vlm import load
from mlx_vlm.trainer.datasets.next_token import VisionDataset
from mlx_vlm.trainer.peft import get_peft_model
from mlx_vlm.trainer.peft.utils import save_adapter
from mlx_vlm.utils import load_config

SKIP = {"input_ids", "attention_mask", "completion_mask", "pixel_values"}


def prepare(ds, i):
    item = ds[i]
    ids = mx.array(np.array(item["input_ids"]))
    comp = mx.array(np.array(item["completion_mask"]))
    pv = mx.array(np.array(item["pixel_values"]))
    extra = {k: mx.array(np.array(v)) for k, v in item.items() if k not in SKIP}
    return ids, comp, pv, extra


def forward_loss(model, ids, comp, pv, extra):
    logits = model(ids[:, :-1], pv, None, **extra).logits.astype(mx.float32)
    targets = ids[:, 1:]
    m = comp[:, 1:].astype(mx.float32)
    # drop the trailing newline that the chat template appends after <end_of_utterance>:
    # generation stops at <end_of_utterance>, so the newline is never produced
    cs = mx.cumsum(m, axis=1)
    m = m * (cs < cs[:, -1:]).astype(mx.float32)
    ce = nn.losses.cross_entropy(logits, targets, reduction="none")
    loss = (ce * m).sum() / m.sum()
    # first answer token accuracy (the informative one)
    first = mx.argmax(m, axis=1)
    pred = mx.argmax(logits, axis=-1)
    hit = (pred[mx.arange(ids.shape[0]), first] == targets[mx.arange(ids.shape[0]), first]).astype(mx.float32)
    return loss, hit.mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--iters", type=int, default=1200, help="micro-steps (one sample each)")
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=32)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--warmup", type=int, default=20, help="optimizer steps")
    ap.add_argument("--eval-every", type=int, default=400)
    ap.add_argument("--n-valid", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    mx.random.seed(a.seed)
    mx.set_cache_limit(256 * 1024 * 1024)  # keep the buffer cache small on an 8 GB machine
    path = Path(a.model)
    model, processor = load(str(path))
    config = load_config(path)
    get_peft_model(model, None, rank=a.rank, alpha=a.alpha, dropout=a.dropout, verbose=True)
    model.train()

    rows = [json.loads(l) for l in open(Path(a.data) / "train.jsonl")]
    vrows = [json.loads(l) for l in open(Path(a.data) / "valid.jsonl")][: a.n_valid]
    order = np.random.default_rng(a.seed).permutation(len(rows))[: a.iters]
    tr = VisionDataset(rows, config, processor, train_on_completions=True)
    va = VisionDataset(vrows, config, processor, train_on_completions=True)

    opt = optim.AdamW(learning_rate=a.lr, weight_decay=0.0)
    loss_and_grad = nn.value_and_grad(model, lambda m, *args: forward_loss(m, *args)[0])

    def evaluate():
        model.eval()
        ls, hs = [], []
        for i in range(len(vrows)):
            ids, comp, pv, extra = prepare(va, i)
            l, h = forward_loss(model, ids, comp, pv, extra)
            mx.eval(l, h)
            ls.append(float(l))
            hs.append(float(h))
        model.train()
        return float(np.mean(ls)), float(np.mean(hs))

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    log = open(out / "train_log.jsonl", "w")
    vl, vh = evaluate()
    print(f"[init] val_loss {vl:.4f}  val_first_token_acc {vh:.3f}", flush=True)
    log.write(json.dumps({"step": 0, "val_loss": vl, "val_first_acc": vh}) + "\n")

    grads_acc, run_loss, t0 = None, [], time.time()
    for it, idx in enumerate(order, start=1):
        ids, comp, pv, extra = prepare(tr, int(idx))
        loss, grads = loss_and_grad(model, ids, comp, pv, extra)
        grads_acc = grads if grads_acc is None else tree_map(lambda x, y: x + y, grads_acc, grads)
        mx.eval(loss, grads_acc)
        run_loss.append(float(loss))
        mx.clear_cache()
        if it % a.accum == 0:
            step = it // a.accum
            opt.learning_rate = a.lr * min(1.0, step / a.warmup)
            opt.update(model, tree_map(lambda g: g / a.accum, grads_acc))
            mx.eval(model.parameters(), opt.state)
            grads_acc = None
        if it % 20 == 0:
            el = time.time() - t0
            print(f"it {it}/{a.iters}  loss {np.mean(run_loss[-20:]):.4f}  {el/it:.2f}s/it  eta {(a.iters-it)*el/it/60:.1f} min  peak {mx.get_peak_memory()/1e9:.1f} GB", flush=True)
        if it % a.eval_every == 0 or it == a.iters:
            vl, vh = evaluate()
            print(f"[{it}] val_loss {vl:.4f}  val_first_token_acc {vh:.3f}", flush=True)
            log.write(json.dumps({"step": it, "train_loss": float(np.mean(run_loss[-a.eval_every:])),
                                  "val_loss": vl, "val_first_acc": vh}) + "\n")
            log.flush()
            save_adapter(model, out / "adapters.safetensors")
    print("saved", list(out.iterdir()))


if __name__ == "__main__":
    main()
