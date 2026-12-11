"""Answer or Retake? - live demo.

Upload a photo, type a question. The system either answers (Qwen3-VL) or says why the photo
is not good enough and how to retake it.

Decision = best configuration of the final report, "Detector + VLM P(unans.), rank mean":
  1. retake detector: frozen CLIP ViT-B/16 image + question embeddings -> 5-seed MLP ensemble
     -> P(unanswerable) and six flaw probabilities;
  2. the VLM's own P("unanswerable" as first token) under the abstain prompt;
  3. each score becomes a percentile of its distribution on the 4,319 VizWiz validation
     questions; the mean of the two percentiles is compared with the cutoff that matches the
     detector's abstention rate (validation: precision 0.71, recall 0.89, F1 0.79).
If the photo passes, the VLM answers the plain short-answer prompt ("unanswerable" banned as
first token); otherwise the most confident flaw is turned into a retake instruction.

Run:  python demo/app.py            (local URL)
      python demo/app.py --share    (public link, e.g. on Colab)
      python demo/app.py --vlm qwen3vl2b   (smaller model, ~5 GB)
"""
from __future__ import annotations

import argparse
import html
import os
import re
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageOps

HERE = Path(__file__).resolve().parent

# ----------------------------------------------------------------- prompts (verbatim from src/run_vlm_hf.py)
SHORT = "Answer the question using a single word or phrase."
ABSTAIN = (
    "Answer the question using a single word or phrase. If the question cannot "
    "be answered from the image, for example because the image is too blurry, "
    "too dark, or does not show the relevant content, reply exactly "
    "\"unanswerable\"."
)

# ----------------------------------------------------------------- retake instructions (verbatim from src/retake.py)
TEMPLATES = {
    "BLR": "The photo is blurry. Hold the phone steady, let it focus, and take it again.",
    "BRT": "The photo is too bright or has glare. Move away from direct light and retake it.",
    "DRK": "The photo is too dark. Turn on a light or the flash and retake it.",
    "FRM": "The item is cut off or too far away. Move the camera back until the whole item is visible.",
    "OBS": "Something is blocking the view. Move your finger or any cover away from the lens.",
    "ROT": "The photo is rotated. Hold the phone upright and retake it.",
    "unrec": "I cannot tell what the photo shows. Point the camera at the item you are asking about and retake it.",
}
FLAW_LABEL = {"BLR": "Blur", "BRT": "Too bright", "DRK": "Too dark", "FRM": "Framing",
              "OBS": "Obstruction", "ROT": "Rotation", "unrec": "Unrecognizable"}
FLAW_ICON = {"BLR": "〰️", "BRT": "☀️", "DRK": "🌑", "FRM": "🔲", "OBS": "✋", "ROT": "🔄", "unrec": "❓"}


def pick_device():
    forced = os.environ.get("DEMO_DEVICE")  # e.g. DEMO_DEVICE=cpu
    if forced:
        return forced, (torch.bfloat16 if forced == "cpu" else torch.float16)
    if torch.cuda.is_available():
        return "cuda", (torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16)
    if torch.backends.mps.is_available():
        return "mps", torch.float16
    return "cpu", torch.bfloat16


class Head(nn.Module):  # same layout as src/train_detector.py
    def __init__(self, d_in, hidden, p, n_out):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, hidden), nn.GELU(), nn.Dropout(p),
            nn.Linear(hidden, hidden // 2), nn.GELU(), nn.Dropout(p),
            nn.Linear(hidden // 2, n_out),
        )

    def forward(self, x):
        return self.net(x)


def percentile(sorted_ref: np.ndarray, x: float) -> float:
    """Mid-rank of x within the reference sample, divided by its size (as scipy.rankdata / n)."""
    lo, hi = np.searchsorted(sorted_ref, x, "left"), np.searchsorted(sorted_ref, x, "right")
    return float((lo + hi) / 2 + 0.5) / len(sorted_ref)


class System:
    def __init__(self, vlm_key: str):
        import open_clip
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.dev, self.dtype = pick_device()
        a = torch.load(HERE / "assets" / "demo_model.pt", map_location="cpu", weights_only=False)
        self.a = a
        if vlm_key not in a["fusion"]:
            raise SystemExit(f"no fusion reference for {vlm_key}; available: {list(a['fusion'])}")
        self.fz = a["fusion"][vlm_key]
        self.ref_det = a["ref_det"].numpy()
        self.ref_un = self.fz["ref_lp_un"].numpy()
        self.flaws = a["flaws"]

        print(f"[demo] device {self.dev}, VLM dtype {self.dtype}", flush=True)
        name, pre = a["clip"]
        self.clip, _, self.pp = open_clip.create_model_and_transforms(name, pretrained=pre)
        self.tok = open_clip.get_tokenizer(name)
        self.clip = self.clip.to(self.dev).eval()
        self.heads = []
        for st in a["states"]:
            h = Head(a["d_in"], a["hidden"], a["dropout"], len(a["tasks"]))
            h.load_state_dict({k: v.float() for k, v in st.items()})
            self.heads.append(h.to(self.dev).eval())
        self.mu, self.sd = a["mu"].to(self.dev), a["sd"].to(self.dev)

        repo = self.fz["repo"]
        print(f"[demo] loading {repo} ...", flush=True)
        self.proc = AutoProcessor.from_pretrained(repo, max_pixels=512 * 512)
        self.vlm = AutoModelForImageTextToText.from_pretrained(
            repo, dtype=self.dtype, device_map=self.dev, attn_implementation="sdpa").eval()
        tk = self.proc.tokenizer
        self.un_ids = sorted({tk.encode(w, add_special_tokens=False)[0]
                              for w in ["unanswerable", "Unanswerable", " unanswerable", " Unanswerable"]})
        self.vlm_name = repo.split("/")[-1]

    # ---------------------------------------------------------- components
    @torch.no_grad()
    def detector(self, img: Image.Image, q: str) -> np.ndarray:
        x = self.pp(img)[None].to(self.dev)
        ie = nn.functional.normalize(self.clip.encode_image(x).float(), dim=-1)
        qe = nn.functional.normalize(self.clip.encode_text(self.tok([q]).to(self.dev)).float(), dim=-1)
        z = (torch.cat([ie, qe], 1) - self.mu) / self.sd
        return torch.stack([torch.sigmoid(h(z)) for h in self.heads]).mean(0)[0].cpu().numpy()

    def _inputs(self, img, text):
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": text}]}]
        t = self.proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
        return self.proc(text=[t], images=[img], return_tensors="pt").to(self.dev)

    @torch.no_grad()
    def vlm_lp_un(self, img, q) -> float:
        out = self.vlm(**self._inputs(img, f"{q}\n{ABSTAIN}"))
        lp = out.logits[0, -1].float().log_softmax(-1)
        return float(torch.logsumexp(lp[self.un_ids], 0))

    @torch.no_grad()
    def vlm_answer(self, img, q, ban_unanswerable: bool = True) -> str:
        """Plain short-answer prompt. ban_unanswerable=False is the vanilla VLM on its own."""
        from transformers import LogitsProcessorList
        inp = self._inputs(img, f"{q}\n{SHORT}")
        plen, un = inp["input_ids"].shape[1], self.un_ids

        def ban_first(ids, scores):
            if ids.shape[1] == plen:
                scores[:, un] = -float("inf")
            return scores
        extra = {"logits_processor": LogitsProcessorList([ban_first])} if ban_unanswerable else {}
        g = self.vlm.generate(**inp, max_new_tokens=24, do_sample=False, temperature=None, top_p=None,
                              top_k=None, **extra)
        return self.proc.tokenizer.decode(g[0, plen:], skip_special_tokens=True).strip()

    def retake_flags(self, p: np.ndarray) -> list[str]:
        th = self.a["flaw_thresholds"]
        rel = {k: p[j] / max(th[k], 1e-6) for j, k in enumerate(self.flaws, start=1)}
        flags = sorted([k for j, k in enumerate(self.flaws, start=1) if p[j] >= th[k]], key=lambda k: -rel[k])
        return flags or [max(rel, key=rel.get)]

    # ---------------------------------------------------------- full pipeline
    def run(self, img: Image.Image, q: str) -> dict:
        img = ImageOps.exif_transpose(img).convert("RGB")
        img.thumbnail((512, 512), Image.BICUBIC)  # the 512-px copies used in every experiment
        t0 = time.time()
        # baseline: the vanilla VLM, plain prompt, no quality check ("always answer")
        vanilla = self.vlm_answer(img, q, ban_unanswerable=False)
        t_van = time.time() - t0
        t0 = time.time()
        p = self.detector(img, q)
        t1 = time.time()
        lp = self.vlm_lp_un(img, q)
        t2 = time.time()
        pd_, pu = percentile(self.ref_det, float(p[0])), percentile(self.ref_un, lp)
        fused = (pd_ + pu) / 2
        abstain = fused >= self.fz["cutoff"]
        res = {"q": q, "p": p, "lp_un": lp, "pct_det": pd_, "pct_vlm": pu, "fused": fused, "vanilla": vanilla,
               "t_vanilla": t_van, "cutoff": self.fz["cutoff"], "abstain": abstain,
               "t_det": t1 - t0, "t_vlm": t2 - t1}
        if abstain:
            res["flags"] = self.retake_flags(p)
            res["reply"] = TEMPLATES[res["flags"][0]]
        else:
            t3 = time.time()
            # same plain-prompt answer as the vanilla model, re-decoded only if it began with "unanswerable"
            van_un = vanilla.lower().strip(" .\"'").startswith("unanswerable")
            res["answer"] = self.vlm_answer(img, q) if van_un else vanilla
            res["t_ans"] = time.time() - t3
            res["reply"] = res["answer"]
        res["t_total"] = time.time() - t0
        return res


# ===================================================================== UI
CSS = """
.gradio-container { max-width: 1280px !important; margin: auto !important;
  font-family: 'Inter', system-ui, -apple-system, sans-serif !important; background: #f6f7fb !important; }
body, gradio-app { background: #f6f7fb !important; }

/* ---------- hero */
#hero { position: relative; overflow: hidden; padding: 34px 38px 30px; border-radius: 26px; color: #fff;
  background: radial-gradient(900px 340px at 0% -10%, rgba(129,140,248,.85) 0%, transparent 60%),
              radial-gradient(700px 300px at 100% 120%, rgba(14,165,233,.75) 0%, transparent 60%),
              linear-gradient(135deg, #0b1023 0%, #1e1b4b 50%, #312e81 100%);
  box-shadow: 0 20px 50px -20px rgba(49,46,129,.55); margin-bottom: 6px; }
#hero .eyebrow { font-size: .78rem; letter-spacing: .16em; text-transform: uppercase; opacity: .75; font-weight: 600; }
#hero h1 { font-size: 2.6rem; line-height: 1.05; margin: 8px 0 10px; font-weight: 850; letter-spacing: -0.03em; color: #fff; }
#hero h1 span { background: linear-gradient(90deg, #a5b4fc, #67e8f9); -webkit-background-clip: text;
  background-clip: text; color: transparent; }
#hero p { margin: 0; max-width: 760px; opacity: .88; font-size: 1.05rem; line-height: 1.5; color: #fff; }
#hero .stats { display: flex; gap: 12px; margin-top: 22px; flex-wrap: wrap; }
#hero .stat { background: rgba(255,255,255,.08); border: 1px solid rgba(255,255,255,.16); border-radius: 14px;
  padding: 10px 16px; min-width: 120px; backdrop-filter: blur(6px); }
#hero .stat b { display: block; font-size: 1.35rem; font-weight: 800; color: #fff; }
#hero .stat span { font-size: .78rem; opacity: .75; }

#hero .eyebrow, #hero p, #hero p b, #hero .stat b, #hero .stat span { color: #fff !important; }
#hero .stat span { opacity: .72; }

/* ---------- layout */
#main { display: grid !important; grid-template-columns: minmax(340px, 4fr) minmax(0, 7fr) !important;
  gap: 18px !important; align-items: start !important; }
#left, #right { min-width: 0 !important; width: auto !important; }
@media (max-width: 900px) { #main { grid-template-columns: 1fr !important; } }

/* ---------- input panel */
.panel { background: #fff !important; border: 1px solid #e6e8f0 !important; border-radius: 22px !important;
  padding: 18px !important; box-shadow: 0 8px 30px -18px rgba(15,23,42,.25); }
.sec-title { font-size: .75rem; font-weight: 700; letter-spacing: .12em; text-transform: uppercase; color: #6366f1; margin: 2px 0 8px; }
#go { background: linear-gradient(135deg,#4f46e5,#0ea5e9) !important; color: #fff !important; font-weight: 700 !important;
  font-size: 1.05rem !important; border: none !important; min-height: 50px; border-radius: 14px !important;
  box-shadow: 0 10px 24px -10px rgba(79,70,229,.7); }
#go:hover { filter: brightness(1.08); }

/* ---------- result area */
.res { color: #0f172a; }
.cmp { display: grid; grid-template-columns: 1fr 1.25fr; gap: 14px; }
.box { border-radius: 20px; padding: 18px 20px; border: 1px solid #e6e8f0; background: #fff; position: relative; }
.box .who { display: flex; align-items: center; gap: 8px; font-size: .74rem; font-weight: 700; letter-spacing: .1em;
  text-transform: uppercase; color: #64748b; }
.box .who i { font-style: normal; font-size: 1rem; }
.box .ans { font-size: 1.45rem; font-weight: 780; line-height: 1.25; margin: 12px 0 8px; color: #0f172a; word-break: break-word; }
.box .note { font-size: .86rem; color: #64748b; line-height: 1.45; }
.box.van { background: #f8fafc; }
.box.van .ans { color: #334155; }
.box.van.bad { background: #fff1f2; border-color: #fecdd3; }
.box.van.bad .ans { color: #9f1239; text-decoration: line-through; text-decoration-color: rgba(159,18,57,.45); }
.box.ours.ok { background: linear-gradient(180deg,#ecfdf5,#fff); border: 2px solid #34d399; }
.box.ours.warn { background: linear-gradient(180deg,#fffbeb,#fff); border: 2px solid #fbbf24; }
.pill { display: inline-flex; align-items: center; gap: 6px; font-size: .76rem; font-weight: 750; padding: 4px 11px;
  border-radius: 999px; margin-top: 10px; }
.ok .pill { background: #d1fae5; color: #047857; }
.warn .pill { background: #fef3c7; color: #b45309; }
.bad .pill { background: #ffe4e6; color: #be123c; }
.van:not(.bad) .pill { background: #e2e8f0; color: #475569; }
.insight { margin-top: 12px; border-radius: 16px; padding: 13px 16px; font-size: .93rem; line-height: 1.5;
  display: flex; gap: 10px; align-items: flex-start; }
.insight.warn { background: #1e1b4b; color: #e0e7ff; }
.insight.ok { background: #ecfeff; color: #155e75; border: 1px solid #a5f3fc; }
.insight.warn, .insight.warn div, .insight.warn b { color: #e0e7ff !important; }
.insight.warn b { color: #fff !important; }
.insight.ok, .insight.ok div { color: #155e75 !important; }

/* pipeline */
.pipe { display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; margin-top: 14px; }
.step { background: #fff; border: 1px solid #e6e8f0; border-radius: 16px; padding: 12px 14px; position: relative; }
.step .n { width: 22px; height: 22px; border-radius: 50%; background: #eef2ff; color: #4f46e5; font-size: .75rem;
  font-weight: 800; display: inline-flex; align-items: center; justify-content: center; }
.step .t { font-size: .74rem; font-weight: 700; color: #64748b; text-transform: uppercase; letter-spacing: .06em; margin-top: 6px; }
.step .v { font-size: 1.15rem; font-weight: 800; margin-top: 2px; color: #0f172a; font-variant-numeric: tabular-nums; }
.step .s { font-size: .76rem; color: #94a3b8; margin-top: 2px; }
.step.final.ok { background: #ecfdf5; border-color: #6ee7b7; }
.step.final.warn { background: #fffbeb; border-color: #fcd34d; }
.step:not(:last-child)::after { content: '›'; position: absolute; right: -9px; top: 50%; transform: translateY(-50%);
  color: #a5b4fc; font-weight: 900; font-size: 1.2rem; z-index: 2; }

/* meter */
.card { background: #fff; border: 1px solid #e6e8f0; border-radius: 20px; padding: 16px 18px; margin-top: 14px; }
.card h4 { margin: 0 0 10px; font-size: .74rem; letter-spacing: .12em; text-transform: uppercase; color: #64748b; font-weight: 750; }
.meter { position: relative; height: 16px; border-radius: 999px;
  background: linear-gradient(90deg, #10b981 0%, #a7f3d0 var(--cut), #fde68a var(--cut), #f59e0b 100%); }
.meter .mk { position: absolute; top: -7px; width: 4px; height: 30px; border-radius: 3px; background: #0f172a;
  box-shadow: 0 0 0 3px #fff; transform: translateX(-2px); }
.meter .cut { position: absolute; top: 20px; transform: translateX(-50%); font-size: .7rem; color: #64748b; white-space: nowrap; }
.mlab { display: flex; justify-content: space-between; font-size: .74rem; color: #64748b; margin-top: 22px; font-weight: 600; }
.two { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }
.row { display: grid; grid-template-columns: 128px 1fr 44px; align-items: center; gap: 10px; margin: 8px 0; font-size: .86rem; color: #334155; }
.track { position: relative; height: 9px; background: #eef2f7; border-radius: 999px; }
.fill { height: 100%; border-radius: 999px; }
.tick { position: absolute; top: -4px; width: 2px; height: 17px; background: #0f172a; opacity: .45; border-radius: 2px; }
.num { text-align: right; font-variant-numeric: tabular-nums; font-weight: 650; }
.hint { font-size: .76rem; color: #94a3b8; margin-top: 6px; line-height: 1.4; }
.flag { color: #dc2626; font-weight: 700; }

/* idle */
.idle { border: 2px dashed #d7dbe8; border-radius: 22px; padding: 46px 30px; text-align: center; color: #64748b; background: #fff; }
.idle .big { font-size: 2.6rem; }
.idle .h { font-size: 1.15rem; font-weight: 700; color: #1e293b; margin-top: 8px; }
.idle .how { display: grid; grid-template-columns: repeat(3,1fr); gap: 10px; margin-top: 22px; text-align: left; }
.idle .how div { background: #f8fafc; border-radius: 14px; padding: 12px 14px; font-size: .84rem; line-height: 1.4; }
.idle .how b { display: block; color: #4f46e5; font-size: .78rem; margin-bottom: 3px; }
.meta { display: flex; gap: 16px; flex-wrap: wrap; margin-top: 12px; color: #64748b; font-size: .8rem; }
.meta b { color: #0f172a; }
.about { font-size: .92rem; line-height: 1.6; color: #334155; }
.about table { width: 100%; border-collapse: collapse; margin-top: 8px; font-size: .86rem; }
.about th, .about td { padding: 7px 10px; border-bottom: 1px solid #e6e8f0; text-align: left; }
.about tr.me td { background: #eef2ff; font-weight: 700; }
footer { display: none !important; }
@media (max-width: 900px) { .cmp, .two, .pipe, .idle .how { grid-template-columns: 1fr; } .step::after { display: none; } }
"""

SPEAK_JS = """() => { const el = document.querySelector('#reply-text');
  if (el && window.speechSynthesis) { speechSynthesis.cancel();
    const u = new SpeechSynthesisUtterance(el.dataset.speak || el.innerText); u.rate = 1.0; speechSynthesis.speak(u); } }"""
LIGHT_JS = """() => { document.body.classList.remove('dark'); document.documentElement.classList.remove('dark'); }"""

IDLE = """<div class='res'><div class='idle'><div class='big'>📷</div>
<div class='h'>Upload a photo and ask a question</div>
<div>You will see what a plain vision-language model says, next to what our system says.</div>
<div class='how'>
 <div><b>1 · Quality check</b>Our retake detector (CLIP + MLP) checks whether the photo can answer the question, in ~0.2 s.</div>
 <div><b>2 · Model's own doubt</b>The VLM is asked whether it would reply “unanswerable”; both signals are fused.</div>
 <div><b>3 · Answer or retake</b>Good photo → an answer. Bad photo → what is wrong and how to fix it.</div>
</div></div></div>"""


def bar(label, value, tick=None, color="#6366f1", right=None):
    t = f"<div class='tick' style='left:{min(tick, 1) * 100:.1f}%'></div>" if tick is not None else ""
    return (f"<div class='row'><div>{label}</div><div class='track'>"
            f"<div class='fill' style='width:{max(min(value, 1), 0.015) * 100:.1f}%;background:{color}'></div>{t}</div>"
            f"<div class='num'>{right or f'{value * 100:.0f}%'}</div></div>")


_MONTH = r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*"
_EXP_Q = re.compile(r"expir|\bexp\b|best before|use by", re.I)
_MON_YY = re.compile(rf"\s*(?:exp\.?\s*)?({_MONTH})\.?\s*[/\-.]?\s*'?(\d{{2}})\s*\.?\s*", re.I)


def speech_text(reply: str, q: str) -> str:
    """Text for the read-aloud button. On expiry labels "MAY 28" means May 2028 (month + 2-digit year),
    but speech engines read it as "May 28th"; say the year in full. The displayed reply is unchanged."""
    m = _MON_YY.fullmatch(reply or "")
    if m and _EXP_Q.search(q or ""):
        return f"{m.group(1).capitalize()} 20{m.group(2)}"
    return reply


def is_unans(text: str) -> bool:
    return text.lower().strip(" .\"'").startswith("unanswerable")


def render(r: dict, sysm: System) -> str:
    th, esc = sysm.a["flaw_thresholds"], html.escape
    vname = esc(sysm.vlm_name)
    van, van_un = r["vanilla"] or "(no answer)", is_unans(r["vanilla"] or "")
    cut = r["cutoff"]

    # ---- side-by-side comparison
    if r["abstain"]:
        top = r["flags"][0]
        van_cls = "van" if van_un else "van bad"
        van_pill = "Also declined" if van_un else "⚠ Answered without checking the photo"
        ours = (f"<div class='box ours warn'><div class='who'><i>🛡️</i>Answer or Retake (ours)</div>"
                f"<div class='ans' id='reply-text' data-speak='{esc(r['reply'])}'>{esc(r['reply'])}</div>"
                f"<div class='note'>Main issue: <b>{FLAW_ICON[top]} {FLAW_LABEL[top]}</b>"
                + (f" · also {', '.join(FLAW_LABEL[f] for f in r['flags'][1:3])}" if len(r["flags"]) > 1 else "")
                + "</div><span class='pill'>↻ Please retake the photo</span></div>")
        if van_un:
            ins = ("<div class='insight ok'>💡 <div>Both decline here, but only our system says <b>what is wrong "
                   "with the photo and how to fix it</b>, so the user can take a better one.</div></div>")
        else:
            ins = (f"<div class='insight warn'>⚠️ <div>The plain model answered <b>“{esc(van)}”</b> from a photo that "
                   f"does not clearly show what was asked. A blind user cannot check the photo, so they would have to trust it. "
                   f"<b>Our system catches this and explains how to retake the photo.</b></div></div>")
    else:
        van_cls = "van"
        van_pill = "Said “unanswerable”" if van_un else "Answered"
        ours = (f"<div class='box ours ok'><div class='who'><i>🛡️</i>Answer or Retake (ours)</div>"
                f"<div class='ans' id='reply-text' data-speak='{esc(speech_text(r['reply'], r.get('q', '')))}'>{esc(r['reply'] or '(empty)')}</div>"
                f"<div class='note'>The photo passed the quality check, so {vname} answered.</div>"
                f"<span class='pill'>✓ Photo is good enough</span></div>")
        if van_un:
            ins = ("<div class='insight ok'>💡 <div>The plain model gave up, but our check found the photo usable "
                   "and returned an answer.</div></div>")
        else:
            ins = (f"<div class='insight ok'>💡 <div>Good photo: both give the same answer. The quality check costs "
                   f"only <b>{r['t_det'] * 1000:.0f} ms</b> and stays out of the way when the photo is fine.</div></div>")
    vanilla = (f"<div class='box {van_cls}'><div class='who'><i>🤖</i>Vanilla VLM · {vname} alone</div>"
               f"<div class='ans'>{esc(van)}</div>"
               f"<div class='note'>Plain prompt, no quality check: it almost always answers, even when the photo "
               f"cannot support an answer.</div><span class='pill'>{van_pill}</span></div>")
    cmp_ = f"<div class='cmp'>{vanilla}{ours}</div>{ins}"

    # ---- pipeline
    fin = "warn" if r["abstain"] else "ok"
    pipe = (
        "<div class='pipe'>"
        f"<div class='step'><span class='n'>1</span><div class='t'>Retake detector</div>"
        f"<div class='v'>P = {r['p'][0]:.2f}</div><div class='s'>CLIP + MLP · {r['t_det'] * 1000:.0f} ms</div></div>"
        f"<div class='step'><span class='n'>2</span><div class='t'>VLM's own doubt</div>"
        f"<div class='v'>P = {np.exp(r['lp_un']):.2f}</div><div class='s'>P(“unanswerable”) · {r['t_vlm']:.2f} s</div></div>"
        f"<div class='step'><span class='n'>3</span><div class='t'>Fused score</div>"
        f"<div class='v'>{r['fused']:.2f}</div><div class='s'>retake if ≥ {cut:.2f}</div></div>"
        f"<div class='step final {fin}'><span class='n'>4</span><div class='t'>Decision</div>"
        f"<div class='v'>{'↻ Retake' if r['abstain'] else '✓ Answer'}</div>"
        f"<div class='s'>total {r['t_total']:.2f} s</div></div></div>")

    # ---- meter
    meter = (f"<div class='card'><h4>Decision · fused score vs. cutoff</h4>"
             f"<div class='meter' style='--cut:{cut * 100:.1f}%'>"
             f"<div class='mk' style='left:{min(max(r['fused'], 0), 1) * 100:.1f}%'></div>"
             f"<div class='cut' style='left:{cut * 100:.1f}%'>cutoff {cut:.2f}</div></div>"
             f"<div class='mlab'><span>← answer</span><span>retake →</span></div></div>")

    # ---- signals + flaws
    sig = ("<div class='card'><h4>Decision signals (percentile among 4,319 VizWiz photos)</h4>"
           + bar("Retake detector", r["pct_det"], None, "#6366f1")
           + bar("VLM doubt", r["pct_vlm"], None, "#0ea5e9")
           + bar("<b>Fused (mean)</b>", r["fused"], cut, "#f59e0b" if r["abstain"] else "#10b981")
           + "<div class='hint'>Each score is ranked against the VizWiz validation set so the two are on the same "
             "scale; the black line is the cutoff.</div></div>")
    fl = "<div class='card'><h4>Photo-quality check (detector)</h4>"
    for j, k in enumerate(sysm.flaws, start=1):
        on = r["p"][j] >= th[k]
        lab = f"{FLAW_ICON[k]} {FLAW_LABEL[k]}"
        fl += bar(f"<span class='flag'>{lab}</span>" if on else lab, float(r["p"][j]), th[k],
                  "#ef4444" if on else "#cbd5e1")
    fl += "<div class='hint'>Red = above that flaw's threshold (black line), chosen on held-out data.</div></div>"

    meta = (f"<div class='meta'><span>Vanilla answer <b>{r['t_vanilla']:.2f} s</b></span>"
            f"<span>Detector <b>{r['t_det'] * 1000:.0f} ms</b></span><span>VLM doubt <b>{r['t_vlm']:.2f} s</b></span>"
            + (f"<span>Our answer <b>{r['t_ans']:.2f} s</b></span>" if "t_ans" in r else "")
            + f"<span>Device <b>{esc(str(sysm.dev))}</b></span></div>")
    return f"<div class='res'>{cmp_}{pipe}{meter}<div class='two'>{sig}{fl}</div>{meta}</div>"


ABOUT = """<div class='about'>
<p><b>The problem.</b> Blind and low-vision users cannot check their photos, and about a third of VizWiz questions
are unanswerable from the photo taken. Vision-language models answer anyway.</p>
<p><b>Our system.</b> A lightweight <b>retake detector</b> (frozen CLIP ViT-B/16 image + question embeddings → MLP,
~1.6 M trainable parameters) predicts whether the photo can answer the question and which flaw it has. Its score is
fused with the VLM's own probability of replying “unanswerable” (rank mean). If the fused score passes the cutoff,
the user gets a retake instruction for the most likely flaw; otherwise the VLM answers.</p>
<table>
<tr><th>System (Qwen3-VL-4B, all 4,319 VizWiz val questions)</th><th>F1 (detect unanswerable)</th><th>Refuses answerable</th></tr>
<tr><td>Vanilla VLM, always answers</td><td>0.00</td><td>0%, but answers every bad photo</td></tr>
<tr><td>VLM prompted to say “unanswerable”</td><td>0.74</td><td>23.8%</td></tr>
<tr><td>Retake detector decides</td><td>0.73</td><td>20.7%</td></tr>
<tr class='me'><td>Detector + VLM doubt, fused (this demo)</td><td>0.79</td><td>17.4%</td></tr>
</table>
</div>"""


def build_ui(sysm: System):
    import gradio as gr

    def go(img, q):
        if img is None:
            return "<div class='res'><div class='idle'><div class='h'>Please upload a photo first.</div></div></div>"
        q = (q or "").strip() or "What is this?"
        return render(sysm.run(img, q), sysm)

    f = sysm.fz["val"]
    theme = gr.themes.Soft(primary_hue="indigo", secondary_hue="sky", neutral_hue="slate",
                           font=[gr.themes.GoogleFont("Inter"), "system-ui", "sans-serif"])
    blocks_kw = {"title": "Answer or Retake?"}
    launch_kw = {}
    if int(gr.__version__.split(".")[0]) >= 6:
        launch_kw.update(theme=theme, css=CSS)
    else:
        blocks_kw.update(theme=theme, css=CSS)
    with gr.Blocks(**blocks_kw) as ui:
        gr.HTML(f"""<div id='hero'><div class='eyebrow'>CS 771 · Visual assistance for blind users</div>
          <h1>Answer or <span>Retake?</span></h1>
          <p>Vision-language models answer even when the photo cannot support an answer. Our system answers when
          the photo allows it and otherwise explains <b>what is wrong with the photo and how to retake it</b>.</p>
          <div class='stats'>
            <div class='stat'><b>{f['F1']:.2f}</b><span>F1, detecting unanswerable</span></div>
            <div class='stat'><b>{f['FAR'] * 100:.1f}%</b><span>answerable refused (lowest)</span></div>
            <div class='stat'><b>0.2 s</b><span>retake detector</span></div>
            <div class='stat'><b>{html.escape(sysm.vlm_name)}</b><span>answering model</span></div>
          </div></div>""")
        with gr.Row(equal_height=False, elem_id="main"):
            with gr.Column(scale=4, elem_classes="panel", elem_id="left"):
                gr.HTML("<div class='sec-title'>1 · Photo</div>")
                img = gr.Image(type="pil", show_label=False, sources=["upload", "webcam", "clipboard"], height=340)
                gr.HTML("<div class='sec-title' style='margin-top:6px'>2 · Question</div>")
                q = gr.Textbox(show_label=False, placeholder="e.g. What is this?  ·  What flavor is this?", lines=1)
                with gr.Row():
                    btn = gr.Button("Ask", elem_id="go", scale=3)
                    clr = gr.Button("Clear", scale=1)
                speak = gr.Button("🔊 Read our reply aloud", size="sm")
                ex_dir = HERE / "examples"
                exs = [[str(ex_dir / n), qq] for n, qq in EXAMPLES if (ex_dir / n).exists()]
                if exs:
                    gr.Examples(exs, [img, q], label="Sample photos (click one, then Ask)", examples_per_page=3)
            with gr.Column(scale=7, elem_id="right"):
                out = gr.HTML(IDLE)
        with gr.Accordion("How it works & results", open=False):
            gr.HTML(ABOUT)
        btn.click(go, [img, q], out).then(None, None, None, js=SPEAK_JS)
        q.submit(go, [img, q], out).then(None, None, None, js=SPEAK_JS)
        speak.click(None, None, None, js=SPEAK_JS)
        clr.click(lambda: (None, "", IDLE), None, [img, q, out])
        ui.load(None, None, None, js=LIGHT_JS)
    return ui, launch_kw


EXAMPLES = []  # filled from examples/examples.txt: "<file>\t<question>" per line
_ex = HERE / "examples" / "examples.txt"
if _ex.exists():
    EXAMPLES = [tuple(l.rstrip("\n").split("\t", 1)) for l in open(_ex) if "\t" in l]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--vlm", default="qwen3vl4b", choices=["qwen3vl4b", "qwen3vl2b"])
    ap.add_argument("--share", action="store_true", help="public gradio.live link")
    ap.add_argument("--port", type=int, default=7860)
    a = ap.parse_args()
    sysm = System(a.vlm)
    print("[demo] warm-up ...", flush=True)
    sysm.run(Image.new("RGB", (512, 384), (128, 128, 128)), "What is this?")
    ui, launch_kw = build_ui(sysm)
    ui.queue().launch(share=a.share, server_port=a.port, **launch_kw)
