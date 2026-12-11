"""Extract frozen image / question embeddings and handcrafted quality features.

Encoders (via open_clip):
  clip    ViT-B-16, OpenAI weights
  siglip  ViT-B-16-SigLIP, WebLI weights

Outputs (data/cache/feats/):
  {enc}_img_{split}.npz   names, emb            (image embeddings, L2-normalised)
  {enc}_q_{split}.npz     qids,  emb            (question embeddings, L2-normalised)
  hand_{split}.npz        names, feats, columns (blur / exposure statistics)

Usage: python src/extract_features.py clip siglip hand
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CACHE, load_iq, load_vqa  # noqa: E402

OUT = CACHE / "feats"
OUT.mkdir(parents=True, exist_ok=True)
ENC = {
    "clip": ("ViT-B-16-quickgelu", "openai"),
    "siglip": ("ViT-B-16-SigLIP", "webli"),
}
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


def image_names(split):
    names = {d["image"] for d in load_vqa(split)} | {d["image"] for d in load_iq(split)}
    return sorted(names)


class ImgDS(torch.utils.data.Dataset):
    def __init__(self, split, names, preprocess):
        self.dir, self.names, self.pp = CACHE / "img512" / split, names, preprocess

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        return self.pp(Image.open(self.dir / self.names[i]).convert("RGB"))


@torch.no_grad()
def run_encoder(key):
    import open_clip
    name, pre = ENC[key]
    model, _, preprocess = open_clip.create_model_and_transforms(name, pretrained=pre)
    tokenizer = open_clip.get_tokenizer(name)
    model = model.to(DEVICE).eval().half()
    # ---- images (accelerator, fp16)
    for split in ["train", "val"]:
        f = OUT / f"{key}_img_{split}.npz"
        if f.exists():
            continue
        names = image_names(split)
        dl = torch.utils.data.DataLoader(ImgDS(split, names, preprocess), batch_size=64,
                                         num_workers=4, shuffle=False)
        embs, t0 = [], time.time()
        for b, x in enumerate(dl):
            e = model.encode_image(x.to(DEVICE).half()).float()
            embs.append(torch.nn.functional.normalize(e, dim=-1).cpu().numpy())
            if b % 20 == 0:
                print(f"[{key}/{split}] images {b*64}/{len(names)}  {time.time()-t0:.0f}s", flush=True)
        np.savez(f, names=np.array(names), emb=np.concatenate(embs).astype(np.float16))
    # ---- questions (CPU, fp32: short sequences, avoids accelerator stalls)
    model = model.float().cpu()
    for split in ["train", "val"]:
        f = OUT / f"{key}_q_{split}.npz"
        if f.exists():
            continue
        data = load_vqa(split)
        qs = [d["question"] for d in data]
        embs = []
        for i in range(0, len(qs), 256):
            e = model.encode_text(tokenizer(qs[i:i + 256])).float()
            embs.append(torch.nn.functional.normalize(e, dim=-1).numpy())
        np.savez(f, qids=np.array([d["qid"] for d in data]),
                 emb=np.concatenate(embs).astype(np.float16))
        print(f"[{key}/{split}] questions done", flush=True)


HAND_COLS = ["lap_var", "lap_var_log", "tenengrad", "mean_y", "std_y", "p05_y", "p95_y",
             "frac_dark", "frac_bright", "entropy", "sat_mean", "edge_density",
             "center_edge_ratio", "aspect", "h_over_w_log"]


def hand_feats(path):
    im = Image.open(path).convert("RGB")
    w, h = im.size
    g = np.asarray(im.convert("L"), dtype=np.float32) / 255.0
    lap = ndimage.laplace(g)
    sx, sy = ndimage.sobel(g, axis=1), ndimage.sobel(g, axis=0)
    mag = np.hypot(sx, sy)
    hsv = np.asarray(im.convert("HSV"), dtype=np.float32) / 255.0
    hist = np.histogram(g, bins=64, range=(0, 1))[0].astype(np.float64)
    p = hist / hist.sum()
    ent = float(-(p[p > 0] * np.log2(p[p > 0])).sum())
    edges = mag > 0.5
    c = edges[h // 4: 3 * h // 4, w // 4: 3 * w // 4].mean()
    lv = float(lap.var())
    return [lv, np.log1p(lv * 1e4), float((mag ** 2).mean()), float(g.mean()), float(g.std()),
            float(np.quantile(g, 0.05)), float(np.quantile(g, 0.95)), float((g < 0.15).mean()),
            float((g > 0.85).mean()), ent, float(hsv[..., 1].mean()), float(edges.mean()),
            float(c / (edges.mean() + 1e-6)), w / h, float(np.log(h / w))]


def _hand_one(args):
    split, n = args
    return hand_feats(CACHE / "img512" / split / n)


def run_hand():
    from multiprocessing import Pool
    for split in ["train", "val"]:
        f = OUT / f"hand_{split}.npz"
        if f.exists():
            continue
        names = image_names(split)
        with Pool(6) as p:
            feats = p.map(_hand_one, [(split, n) for n in names], chunksize=64)
        np.savez(f, names=np.array(names), feats=np.array(feats, dtype=np.float32),
                 columns=np.array(HAND_COLS))
        print(f"[hand/{split}] {len(names)} images", flush=True)


if __name__ == "__main__":
    for k in sys.argv[1:]:
        run_hand() if k == "hand" else run_encoder(k)
