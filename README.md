# Answer or Retake?

**Low-compute answerability and actionable photo feedback for visual assistance of blind users**

Course project for **BMI/CS 771: Computer Vision** at the University of Wisconsin–Madison (Fall 2026), by Avyakt Garg, Hemant Chandak and Maithil Mehta.

📄 [Final report](deliverables/3_Final_Report.pdf) · 🖥️ [Slides](deliverables/4_Presentation_Slides.pdf) ([pptx](deliverables/4_Presentation_Slides.pptx)) · 🎛️ [Live demo](demo/)

---

## Overview

Blind and low-vision people often use apps that let them photograph something and ask a question about it, such as *"What does this label say?"* Many of these photos are blurry, dark, badly framed or miss the object, so the question cannot be answered from the image. About **32% of the questions in the VizWiz dataset are labelled unanswerable** by human annotators. Vision-language models (VLMs) usually answer anyway, which is risky when the question is about a medicine label.

This project builds a system that, for each photo and question, either **answers** or **asks the user to retake the photo and says how to fix it**:

> "The image is blurry. Hold the phone steady and take it again."

![Example predictions](figures/examples.png)

*Examples from the VizWiz validation set: the detector's probability that the question is unanswerable (P), the flaw it names, and the crowd label.*

## How it works

```mermaid
flowchart LR
    A["Photo + question"] --> B["Retake detector<br/>1.6M-param head on frozen CLIP"]
    A --> C["Vision-language model<br/>Qwen3-VL"]
    B -- "P(unanswerable)" --> D{"Fused score in the<br/>top 40%?"}
    C -- "P(unanswerable)" --> D
    B -. "flaw scores" .-> F
    D -- No --> E["VLM answers the question"]
    D -- Yes --> F["Retake instruction for the detector's top flaw<br/>blur, too dark, too bright, framing, obstruction,<br/>rotation, or unrecognizable"]
```

1. **Retake detector.** Frozen CLIP ViT-B/16 embeddings of the image and of the question feed a small multi-task MLP (1.6M parameters, 5-seed ensemble). It predicts whether the question is answerable, which of six image-quality flaws are present, and whether the photo is unrecognizable.
2. **Vision-language model.** A VLM (Qwen3-VL 2B/4B/8B, Qwen2.5-VL-3B) answers the question. Its own probability of replying "unanswerable" is a second signal.
3. **Fusion and feedback.** The two unanswerability scores are turned into ranks over the validation questions and averaged. The system refuses the top-ranked 40%, the same share as the detector alone. A refused question gets a retake instruction for the flaw the detector is most confident about (relative to that flaw's threshold); the flaw scores only choose the instruction, not whether to refuse.

The report's main system (Fig. 1) uses the detector score alone to decide; the fused gate above is its best-performing variant and is what the demo runs.

We also fine-tuned Qwen3-VL-4B with LoRA on 8,000 VizWiz questions and compared all gating strategies at the same refusal rate.

## Key results

All results are on the full official VizWiz-VQA validation split (4,319 questions), on one NVIDIA L4 GPU.

- **VLMs rarely refuse on their own.** With a plain prompt, every model refuses at most 6% of questions, although 32% are unanswerable.
- **A tiny detector that looks at both the photo and the question works well.** It reaches an average precision (AP) of 0.805 for spotting unanswerable questions. With the photo alone it drops to 0.69, and with the question alone to 0.55.
- **The retake advice is usually right.** For 69% of flagged unanswerable photos, the flaw we tell the user to fix is one that most human annotators marked (39% by chance).
- **Combining the detector with the VLM wins at every model size**, and gives the fewest wrong refusals:

| | Qwen2.5-VL-3B | Qwen3-VL-2B | Qwen3-VL-4B | Qwen3-VL-8B |
|---|---|---|---|---|
| VLM's own "unanswerable" score (AP) | 0.768 | 0.806 | 0.836 | 0.838 |
| Our detector alone (AP) | 0.805 | 0.805 | 0.805 | 0.805 |
| **Detector + VLM, fused (AP)** | **0.834** | **0.858** | **0.869** | **0.871** |
| Answerable questions wrongly refused (fused) | 19.2% | 18.6% | 17.4% | 18.1% |

- **Fine-tuning helps but does not fix over-refusing.** LoRA makes Qwen3-VL-4B refuse more readily, but it still refuses 27% of answerable questions. With the detector deciding when to refuse, this drops to 21%.

See the [final report](deliverables/3_Final_Report.pdf) for the full method, ablations and discussion.

## Repository structure

```
├── deliverables/        proposal, mid-term report, final report, slides (PDF + PPTX)
├── demo/                Gradio demo: upload a photo, ask a question, get an answer or retake advice
├── src/                 all code: data preparation, features, detector, VLM inference, LoRA, analysis
├── gcp/                 scripts that set up the Google Cloud L4 GPU VM and run the GPU experiments
├── results/
│   ├── vlm/             per-question outputs of every VLM run (answer, log-probabilities, latency)
│   ├── detector/        detector metrics and per-question probabilities (5 seeds + ensemble)
│   ├── cost/            latency and memory benchmarks
│   └── summary.json     every number reported in the final report
├── figures/             figures used in the report and slides
├── runs/                LoRA configs and training logs
├── data/                VizWiz annotations and LoRA training lists (images are downloaded separately)
├── requirements.txt     laptop (Apple silicon, MLX) environment; the GPU setup is in gcp/vm_setup.sh
├── requirements-analysis.txt   minimal packages to recompute the metrics from results/
├── run_all.sh           end-to-end laptop pipeline
└── LICENSE              MIT License
```

### Main code

| File | What it does |
|---|---|
| `src/extract_features.py` | frozen CLIP image and question embeddings |
| `src/train_detector.py` | multi-task retake detector and its ablations |
| `src/retake.py` | maps predicted flaws to retake instructions; checks them against crowd labels |
| `src/run_vlm_hf.py` | VLM inference on GPU (Qwen3-VL, Qwen2.5-VL) with plain, abstain and self-assessment prompts |
| `src/train_lora_hf.py` | LoRA fine-tuning of Qwen3-VL-4B |
| `src/analyze.py`, `src/evallib.py` | metrics, gating and fusion, tables and figures |
| `src/common.py` | data loading, VQA accuracy, shared helpers |

## Getting started

**Try the demo.** On a machine with a GPU (or Google Colab):

```bash
pip install -r demo/requirements.txt
python demo/app.py          # opens http://127.0.0.1:7860
```

See [`demo/README.md`](demo/README.md) for Colab instructions.

**Recompute the metrics.** All per-question outputs are included, so every number in the report can be recomputed on a CPU in about two minutes:

```bash
pip install -r requirements-analysis.txt
python src/analyze.py clip_img_q     # metrics, tables and figures
python src/retake.py clip_img_q      # retake-advice agreement with crowd labels
```

**Run everything from scratch.** `run_all.sh` downloads VizWiz (about 15 GB of images), extracts the CLIP features, trains the detector, runs the laptop VLM experiments and regenerates the analysis. The GPU experiments (Qwen3-VL, Qwen2.5-VL in bf16, LoRA) are launched with `gcp/launch.sh`, which creates a Google Cloud L4 VM, installs the environment (`gcp/vm_setup.sh`) and runs the jobs; `gcp/pull.sh` copies the results back, after which `src/analyze.py` updates every number.

> Early pilot runs were done on an 8 GB Apple M1 laptop with SmolVLM-500M/2.2B and 4-bit Qwen2.5-VL-3B (`src/run_vlm.py`, `src/train_lora.py`, using MLX). The final results above come from the GPU runs.

## Data and acknowledgements

This project uses the [VizWiz-VQA](https://vizwiz.org/tasks-and-datasets/vqa/) and [VizWiz Image Quality Issues](https://vizwiz.org/tasks-and-datasets/image-quality-issues/) datasets (CC BY 4.0). The annotations in `data/raw/` are redistributed from the official release; the images are not included. Models: [CLIP](https://github.com/mlfoundations/open_clip), [Qwen3-VL](https://huggingface.co/Qwen), [Qwen2.5-VL](https://huggingface.co/Qwen) and [SmolVLM](https://huggingface.co/HuggingFaceTB).

## License

The code in this repository is released under the [MIT License](LICENSE). The VizWiz annotations in `data/raw/` keep their original CC BY 4.0 license.

## Authors

Avyakt Garg, Hemant Chandak, Maithil Mehta, University of Wisconsin–Madison.
