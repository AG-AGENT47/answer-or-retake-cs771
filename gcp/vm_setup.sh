#!/bin/bash
# Runs ON the GPU VM, from the unpacked project root. Installs deps, fetches val images, caches 512-px copies.
set -euxo pipefail
cd "$(dirname "$0")/.."
rm -rf .venv; command -v apt-get >/dev/null && sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -q python3-venv >/dev/null
python3 -m venv .venv && . .venv/bin/activate
pip install -q -U pip
pip install -q torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -q -U "transformers>=4.57" accelerate peft pandas scikit-learn scipy pillow matplotlib huggingface_hub
python -c "import torch;assert torch.cuda.is_available();print(torch.cuda.get_device_name())"
mkdir -p data/raw logs && cd data/raw
B=https://vizwiz.cs.colorado.edu
[ -f val.zip ] || curl -sSL -C - -o val.zip $B/VizWiz_final/images/val.zip
[ -d vqa_ann ] || unzip -o -q Annotations.zip -d vqa_ann
[ -d iq_ann ]  || unzip -o -q iq_annotations.zip -d iq_ann
cd ../.. && python src/prepare_images.py val
ls data/cache/img512/val | wc -l
