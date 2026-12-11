"""Resize the VizWiz images referenced by the VQA / quality annotations.

Images are read directly from the official zip archives (no extraction) and
re-saved with a longest side of 512 pixels.  The same 512-pixel copies are
fed to the CLIP/SigLIP encoders (which resize again to their native
resolution) and to the vision-language models, so that all methods see
identical pixels.

Usage:  python src/prepare_images.py train val
"""
import io
import sys
import zipfile
from multiprocessing import Pool
from pathlib import Path

from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CACHE, RAW, load_iq, load_vqa  # noqa: E402

MAXSIDE = 512


def _work(args):
    zpath, names, outdir = args
    done = 0
    with zipfile.ZipFile(zpath) as z:
        index = {Path(n).name: n for n in z.namelist() if n.lower().endswith(".jpg")}
        for n in names:
            out = Path(outdir) / n
            if out.exists():
                continue
            try:
                im = Image.open(io.BytesIO(z.read(index[n])))
                im = ImageOps.exif_transpose(im).convert("RGB")
                im.thumbnail((MAXSIDE, MAXSIDE), Image.BICUBIC)
                im.save(out, quality=92)
                done += 1
            except Exception as e:  # pragma: no cover
                print("FAILED", n, e, flush=True)
    return done


def main(splits):
    for split in splits:
        names = {d["image"] for d in load_vqa(split)}
        names |= {d["image"] for d in load_iq(split)}
        names = sorted(names)
        out = CACHE / "img512" / split
        out.mkdir(parents=True, exist_ok=True)
        zpath = str(RAW / f"{split}.zip")
        nproc = 6
        chunks = [(zpath, names[i::nproc], str(out)) for i in range(nproc)]
        with Pool(nproc) as p:
            total = sum(p.map(_work, chunks))
        print(f"{split}: requested {len(names)}, newly written {total}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] or ["train", "val"])
