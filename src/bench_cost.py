"""Latency and memory benchmark on the laptop (desktop environment running).

Measures, for 40 random validation questions after 3 warm-up queries:
  * each VLM (plain prompt, greedy, max 12 new tokens): median / mean wall-clock
    latency and peak accelerator memory reported by MLX;
  * the retake detector pipeline: CLIP ViT-B/16 image + text encoding followed by
    the trained MLP head (PyTorch, MPS), including image decoding.

Usage: python src/bench_cost.py [--adapter path] [--tag lora]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CACHE, RESULTS  # noqa: E402
from run_vlm import MODELS, build_prompt, val_subset  # noqa: E402


def bench_vlm(key, adapter=None, n=40):
    import mlx.core as mx
    from mlx_vlm import load, stream_generate
    from mlx_vlm.prompt_utils import apply_chat_template
    from mlx_vlm.utils import load_config
    path = MODELS[key]
    model, proc = load(path, adapter_path=adapter) if adapter else load(path)
    cfg = load_config(path)
    if key.startswith("smol"):
        proc.image_processor.size = {"longest_edge": 384}
    items = val_subset(n + 3, "val", seed=123)
    lat, peak = [], 0.0
    for k, d in enumerate(items):
        pr = apply_chat_template(proc, cfg, build_prompt("plain", d["question"]), num_images=1)
        img = str(CACHE / "img512" / "val" / d["image"])
        mx.reset_peak_memory()
        t0 = time.time()
        for r in stream_generate(model, proc, pr, image=img, max_tokens=12, temperature=0.0):
            peak = max(peak, float(r.peak_memory))
        if k >= 3:
            lat.append(time.time() - t0)
    return {"median_s": float(np.median(lat)), "mean_s": float(np.mean(lat)),
            "p90_s": float(np.quantile(lat, 0.9)), "peak_gb": peak, "n": len(lat)}


def bench_detector(n=40):
    import open_clip
    import torch
    from PIL import Image
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    name, pre = "ViT-B-16-quickgelu", "openai"
    model, _, pp = open_clip.create_model_and_transforms(name, pretrained=pre)
    tok = open_clip.get_tokenizer(name)
    model = model.to(dev).eval().half()
    head = torch.nn.Sequential(torch.nn.Linear(1024, 1024), torch.nn.GELU(),
                               torch.nn.Linear(1024, 512), torch.nn.GELU(),
                               torch.nn.Linear(512, 8)).to(dev).eval()
    items = val_subset(n + 3, "val", seed=123)
    lat = []
    with torch.no_grad():
        for k, d in enumerate(items):
            t0 = time.time()
            x = pp(Image.open(CACHE / "img512" / "val" / d["image"]).convert("RGB"))[None].to(dev).half()
            ie = model.encode_image(x).float()
            qe = model.encode_text(tok([d["question"]]).to(dev)).float()
            z = torch.cat([torch.nn.functional.normalize(ie, dim=-1),
                           torch.nn.functional.normalize(qe, dim=-1)], 1)
            _ = torch.sigmoid(head(z)).cpu().numpy()
            if k >= 3:
                lat.append(time.time() - t0)
    mem = torch.mps.driver_allocated_memory() / 1e9 if dev == "mps" else None
    return {"median_s": float(np.median(lat)), "mean_s": float(np.mean(lat)),
            "p90_s": float(np.quantile(lat, 0.9)), "peak_gb": mem, "n": len(lat),
            "params_m": sum(p.numel() for p in model.parameters()) / 1e6}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--which", default="detector,smol500,smol22,qwen3b")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--tag", default="zs")
    a = ap.parse_args()
    out = RESULTS / "cost"
    out.mkdir(parents=True, exist_ok=True)
    for w in a.which.split(","):
        res = bench_detector() if w == "detector" else bench_vlm(w, a.adapter)
        print(w, a.tag, json.dumps(res), flush=True)
        json.dump(res, open(out / f"{w}_{a.tag}.json", "w"), indent=1)
