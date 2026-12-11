#!/bin/sh
# Official VizWiz hosts (academic-use datasets). ~15 GB of images; annotations are small.
cd "$(dirname "$0")/.." && mkdir -p data/raw && cd data/raw
B=https://vizwiz.cs.colorado.edu
curl -L -o Annotations.zip     $B/VizWiz_final/vqa_data/Annotations.zip
curl -L -o iq_annotations.zip  $B/VizWiz_final/image_quality/annotations.zip
curl -L -C - -o val.zip        $B/VizWiz_final/images/val.zip
curl -L -C - -o train.zip      $B/VizWiz_final/images/train.zip
unzip -o -q Annotations.zip -d vqa_ann
unzip -o -q iq_annotations.zip -d iq_ann
python - <<'PY'
from huggingface_hub import snapshot_download
for r in ["mlx-community/SmolVLM-500M-Instruct-bf16", "mlx-community/SmolVLM-Instruct-4bit",
          "mlx-community/Qwen2.5-VL-3B-Instruct-4bit"]:
    snapshot_download(r)
PY
