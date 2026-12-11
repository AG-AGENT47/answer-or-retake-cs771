# Live demo: Answer or Retake?

Upload a photo, type a question. The assistant either **answers** (Qwen3-VL-4B) or says
**why the photo is not good enough and how to retake it** (retake detector).

## Configuration (the best one in the final report)

**Detector + VLM P(unanswerable), rank mean, with Qwen3-VL-4B**:

1. The retake detector (frozen CLIP ViT-B/16 image + question embeddings, 5-seed MLP
   ensemble) gives P(unanswerable) and six flaw probabilities.
2. Qwen3-VL-4B gives its own probability of replying "unanswerable" (abstain prompt).
3. Each score is turned into a percentile of its distribution on the 4,319 VizWiz
   validation questions. If the mean of the two percentiles is above the cutoff, the
   photo is sent back with the instruction for the most confident flaw. Otherwise
   Qwen3-VL-4B answers.

On the validation split this gives precision 0.71, recall 0.89, F1 0.79, and refuses
17.4% of answerable questions, the lowest of all systems (rebuilt by `build_assets.py`,
same numbers as `results/summary.json`).

## Run it on Google Colab (easiest; no setup on your laptop)

1. Make the zip (from the project root): `zip -r demo.zip demo -x "demo/build_assets.py"`
2. Open `demo/Answer_or_Retake_Demo.ipynb` in Colab (File → Upload notebook).
3. Runtime → Change runtime type → **GPU**.
4. Run the 3 cells. Upload `demo.zip` when asked. The last cell prints a
   `https://….gradio.live` link: open it.

The first start downloads Qwen3-VL-4B (~9 GB) and CLIP, which takes about 3–5 minutes.
After that each question takes a few seconds.

## Run it on any machine with a GPU

```
pip install -r demo/requirements.txt
python demo/app.py            # http://127.0.0.1:7860
python demo/app.py --share    # public link
python demo/app.py --vlm qwen3vl2b   # smaller model (~5 GB) if memory is short
```

## Files

| File | What it is |
|---|---|
| `app.py` | the demo (model + Gradio interface) |
| `assets/demo_model.pt` | detector weights, thresholds and fusion reference distributions (16 MB) |
| `examples/` | the sample photos shown in the app (`examples.txt`: file and question per line) |
| `build_assets.py` | rebuilds `assets/` from the cached CLIP features and the GPU outputs (about 1 minute on a CPU) |
| `Answer_or_Retake_Demo.ipynb` | Colab notebook |

## Tips for the talk

* Start the notebook **30 minutes before** and keep the tab open (Colab disconnects idle sessions).
* Try both of your photos once before the talk. If the good photo gets sent back, retake
  it closer, in good light, with the object filling the frame.
* Good photo: an object filling the frame, in good light, with a simple question
  ("What is this?", "What flavor is this?").
* Bad photo: blurred by moving the phone, in a dark room, or with a finger over the lens.
* The "Read the reply aloud" button uses the browser's speech, as a blind user would hear it.
* If the network fails, show the sample photos from a screen recording.
