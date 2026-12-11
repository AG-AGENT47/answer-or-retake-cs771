"""Create a local copy of SmolVLM-2.2B (4-bit) whose preprocessing matches inference: one 384-px tile,
no image splitting.  The weights are symlinked from the Hugging Face cache; only the processor
configuration is rewritten.  Used by src/train_lora.py (src/run_vlm.py sets the same size at run time).
"""
import json
import os
import sys
from pathlib import Path

from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parent.parent


def main(key="smol22", repo="mlx-community/SmolVLM-Instruct-4bit"):
    src = Path(snapshot_download(repo))
    dst = ROOT / "runs" / "models" / f"{key}_384"
    dst.mkdir(parents=True, exist_ok=True)
    for f in os.listdir(src):
        d = dst / f
        if d.exists() or d.is_symlink():
            d.unlink()
        os.symlink(os.path.realpath(src / f), d)
    p = src / "preprocessor_config.json"
    c = json.load(open(p))
    (dst / "preprocessor_config.json").unlink()
    c["size"] = {"longest_edge": 384}
    c["do_image_splitting"] = False
    c["max_image_size"] = {"longest_edge": 384}
    json.dump(c, open(dst / "preprocessor_config.json", "w"), indent=1)
    print("wrote", dst)


if __name__ == "__main__":
    main(*sys.argv[1:])
