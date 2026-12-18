"""
Knee Osteoarthritis KL Grading - research prototype (MSc project).

Model: the ORIGINAL ten-checkpoint ensemble (5 x ConvNeXt-Tiny + 5 x EfficientNetV2-S), with the
original preprocessing, decoder, temperature scaling, review threshold and APS conformal sets.
Added: Grad-CAM heatmaps, a plain-language reliability panel, an unfamiliar-image check,
site calibration from a small labelled sample, a downloadable PDF report and a model card.
Version 2: a knee check that rejects non-knee images (zero-shot CLIP), a plain-English result card for
non-specialists, and a generative AI assistant (Hugging Face Inference, grounded on the result only,
with a pre-written fallback). Set the Space secret HF_TOKEN to enable the assistant.

Not a medical device. Not for diagnosis or treatment.
"""
import os, io, json, time, zipfile, tempfile, re, textwrap
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import gradio as gr
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from torchvision import transforms
from torchvision.models import convnext_tiny, efficientnet_v2_s

# ------------------------------------------------------------------------------------------------
# Configuration (all values come from the project's saved files; nothing is re-fitted here)
# ------------------------------------------------------------------------------------------------
HERE = Path(__file__).resolve().parent
MODEL_DIR = Path(os.environ.get("KNEE_APP_MODELS", HERE / "models"))
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.set_num_threads(max(1, os.cpu_count() or 1))
EPS = 1e-12
GRADES = [f"KL{i}" for i in range(5)]

RECIPE = json.loads((MODEL_DIR / "ensemble_recipe.json").read_text())
UNC = json.loads((MODEL_DIR / "uncertainty_config.json").read_text())
CONF = json.loads((MODEL_DIR / "conformal_config.json").read_text())
REF = json.loads((MODEL_DIR / "reference_stats.json").read_text()) if (MODEL_DIR / "reference_stats.json").exists() else {}
FIRST_LOOK = json.loads((MODEL_DIR / "final_test.json").read_text()) if (MODEL_DIR / "final_test.json").exists() else {}

MEMBERS = RECIPE["members"]
CUTS = np.asarray(RECIPE["cuts"], dtype=float)
TEMPERATURE = float(UNC["temperature"])
REVIEW_THRESHOLD = float(UNC["confidence_threshold"])
QHAT = float(CONF["qhat"])
ALPHA = 0.10
DEV_KL1_RECALL = RECIPE.get("oof_metrics", {}).get("KL1_recall")

GRADE_TEXT = {
    0: "No radiographic features of osteoarthritis.",
    1: "Doubtful: possible joint-space narrowing and possible small osteophyte.",
    2: "Minimal: definite osteophytes, possible joint-space narrowing.",
    3: "Moderate: multiple osteophytes, definite joint-space narrowing, some sclerosis.",
    4: "Severe: large osteophytes, marked joint-space narrowing, severe sclerosis, possible bone deformity.",
}

# ------------------------------------------------------------------------------------------------
# Preprocessing and ensemble (identical to Notebook 02 / Notebook 18)
# ------------------------------------------------------------------------------------------------
EVAL_TF = transforms.Compose([
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def to_gray224(image):
    if not isinstance(image, Image.Image):
        image = Image.open(image)
    image = image.convert("L")
    if image.size != (224, 224):
        image = image.resize((224, 224), Image.Resampling.BICUBIC)
    return np.asarray(image, dtype=np.uint8).copy()


def prepare_xray(image):
    return EVAL_TF(Image.fromarray(to_gray224(image))).unsqueeze(0)


def build_model(arch):
    if arch == "convnext_tiny":
        return convnext_tiny(weights=None, num_classes=5)
    if arch == "efficientnet_v2_s":
        return efficientnet_v2_s(weights=None, num_classes=5)
    raise ValueError(f"Unsupported architecture: {arch}")


MODELS = {}


def load_models():
    if MODELS:
        return
    for arch in MEMBERS:
        for fold in range(5):
            m = build_model(arch)
            m.load_state_dict(torch.load(MODEL_DIR / arch / f"fold{fold}.pt", map_location="cpu", weights_only=True), strict=True)
            MODELS[(arch, fold)] = m.eval().to(DEVICE)


@torch.inference_mode()
def ensemble_probs(batch):
    """batch: (n, 3, 224, 224). 5 folds per architecture, flip TTA, mean over folds, then over architectures."""
    batch = batch.to(DEVICE)
    per_arch = []
    for arch in MEMBERS:
        per_fold = []
        for fold in range(5):
            m = MODELS[(arch, fold)]
            with torch.autocast(device_type=DEVICE.type, enabled=DEVICE.type == "cuda"):
                both = m(torch.cat([batch, torch.flip(batch, dims=[3])])).float().softmax(1)   # one pass, same result
                p = (both[:len(batch)] + both[len(batch):]) / 2
            per_fold.append(p.cpu().numpy())
        per_arch.append(np.mean(per_fold, axis=0))
    return np.mean(per_arch, axis=0)


# ------------------------------------------------------------------------------------------------
# Original reliability methodology (Notebook 18), with optional site calibration
# ------------------------------------------------------------------------------------------------
def temperature_scale(p, T=TEMPERATURE):
    p = np.atleast_2d(np.asarray(p, float))
    z = np.log(np.clip(p, EPS, 1.0)) / T
    z -= z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def norm_entropy(p):
    p = np.clip(np.asarray(p, float), EPS, 1.0)
    return float(-(p * np.log(p)).sum() / np.log(5))


def aps_scores(P):
    P = np.atleast_2d(np.asarray(P, float))
    order = np.argsort(-P, axis=1, kind="stable")
    cum = np.cumsum(np.take_along_axis(P, order, axis=1), axis=1)
    S = np.empty_like(P)
    np.put_along_axis(S, order, cum, axis=1)
    return S


def aps_sets(P, qhat):
    P = np.atleast_2d(np.asarray(P, float))
    inc = aps_scores(P) <= qhat + 1e-12
    inc[np.arange(len(P)), P.argmax(1)] = True   # the original method always includes the argmax
    return inc


def decode_cuts(P, cuts):
    return np.digitize(np.atleast_2d(P) @ np.arange(5), cuts).astype(int)


def reliability(raw, site=None):
    cuts = np.asarray(site["cuts"]) if site else CUTS
    qhat = float(site["qhat"]) if site else QHAT
    cal = temperature_scale(raw)[0]
    conf = float(cal.max())
    mask = aps_sets(raw, qhat)[0]
    return dict(main_grade=int(decode_cuts(raw, cuts)[0]), argmax_grade=int(cal.argmax()), confidence=conf,
                entropy=norm_entropy(cal), flagged=bool(conf < REVIEW_THRESHOLD),
                set_grades=[i for i in range(5) if mask[i]], raw=np.asarray(raw, float), calibrated=cal,
                site_calibrated=bool(site))


# ------------------------------------------------------------------------------------------------
# Grad-CAM (last convolutional stage). For speed it is averaged over CAM_FOLDS folds of each architecture
# (default 1 fold each = 2 of the 10 networks); set CAM_FOLDS=5 to use all ten.
CAM_FOLDS = int(os.environ.get("CAM_FOLDS", "1"))
# ------------------------------------------------------------------------------------------------
def gradcam(x, target):
    x = x.to(DEVICE)
    cams = []
    for (arch, fold), m in MODELS.items():
        if fold >= CAM_FOLDS:
            continue
        store = {}
        h = m.features[-1].register_forward_hook(lambda mod, i, o: store.__setitem__("a", o))
        try:
            with torch.enable_grad():
                out = m(x)
                g = torch.autograd.grad(out[0, target], store["a"])[0]
            a = store["a"].detach()
            cam = torch.relu((g.mean(dim=(2, 3), keepdim=True) * a).sum(1, keepdim=True))
            cam = torch.nn.functional.interpolate(cam, size=(224, 224), mode="bilinear", align_corners=False)[0, 0]
            cams.append((cam / (cam.max() + 1e-8)).cpu().numpy())
        finally:
            h.remove()
    cam = np.mean(cams, axis=0)
    return cam / (cam.max() + 1e-8)


def overlay(gray, cam, alpha=0.45):
    rgb = np.stack([gray] * 3, -1).astype(float) / 255
    heat = plt.get_cmap("jet")(cam)[..., :3]
    return Image.fromarray((np.clip((1 - alpha) * rgb + alpha * heat, 0, 1) * 255).astype(np.uint8))


# ------------------------------------------------------------------------------------------------
# Unfamiliar-image check (the external study showed that dataset shift degrades accuracy and coverage)
# ------------------------------------------------------------------------------------------------
def image_checks(original, gray, ent):
    w, h = original.size
    warn = []
    if min(w, h) < 200:
        warn.append(f"Low resolution ({w}x{h} px): the image is enlarged to 224 px. In our external test, small "
                    "images from another source were graded much less accurately.")
    if max(w, h) / min(w, h) > 1.6:
        warn.append("Wide image: it may show both knees or extra anatomy. Crop to a single knee joint.")
    if original.mode in ("RGB", "RGBA"):
        a = np.asarray(original.convert("RGB"), dtype=float)
        if np.abs(a[..., 0] - a[..., 1]).mean() > 8 or np.abs(a[..., 1] - a[..., 2]).mean() > 8:
            warn.append("Colour image: the model expects a grayscale radiograph.")
    sat = float((gray >= 250).mean())
    if sat > 0.5:
        warn.append(f"Over-exposed: {sat:.0%} of pixels are saturated white.")
    if REF:
        mu, sd = float(gray.mean()), float(gray.std())
        if not (REF["mean_p01"] <= mu <= REF["mean_p99"]) or not (REF["std_p01"] <= sd <= REF["std_p99"]):
            warn.append("Brightness or contrast is unlike the training radiographs.")
        if "entropy_p95" in REF and ent > REF["entropy_p95"]:
            warn.append("The model is unusually uncertain for this image (top 5% of training images).")
    return warn


def traffic_light(res, warn):
    s = len(res["set_grades"])
    if s >= 3:
        return "red", "Refer for radiologist review", "The plausible range spans three or more grades."
    if s == 2 or res["flagged"] or warn:
        why = []
        if s == 2:
            why.append("two grades are plausible")
        if res["flagged"]:
            why.append("confidence is below the review threshold")
        if warn:
            why.append("the image looks unlike the training data")
        return "amber", "Interpret with caution", "Because " + ", ".join(why) + "."
    return "green", "Confident single grade", "One grade, above the confidence threshold, typical image."


def light_html(colour, title, why):
    c = {"green": "#1e8e3e", "amber": "#e37400", "red": "#c5221f"}[colour]
    return (f"<div style='display:flex;align-items:center;gap:14px;padding:12px 14px;border-radius:10px;"
            f"border:1px solid {c};background:{c}14'><div style='width:28px;height:28px;border-radius:50%;"
            f"background:{c};flex:none'></div><div><div style='font-weight:700;font-size:1.05em;color:{c}'>{title}</div>"
            f"<div style='font-size:.92em'>{why}</div></div></div>")


def range_text(grades):
    names = [f"KL{g}" for g in grades]
    if len(grades) > 1 and grades == list(range(grades[0], grades[-1] + 1)):
        return f"KL{grades[0]}-KL{grades[-1]}"
    return ", ".join(names)


def prob_chart(res):
    """Dark-styled bar chart: brightest bar = main grade, blue = still possible, grey = unlikely."""
    bg, fg, grid = "#0d1117", "#e6edf3", "#30363d"
    fig, ax = plt.subplots(figsize=(5.6, 2.9), facecolor=bg)
    ax.set_facecolor(bg)
    cols = ["#484f58"] * 5
    for g in res["set_grades"]:
        cols[g] = "#388bfd"
    cols[res["main_grade"]] = "#79c0ff"
    ax.bar(GRADES, res["raw"], color=cols)
    for i, v in enumerate(res["raw"]):
        ax.text(i, v + 0.02, f"{v:.0%}", ha="center", fontsize=9, color=fg)
    ax.set_ylim(0, min(1.12, max(0.35, float(res["raw"].max()) + 0.15)))
    ax.set_ylabel("Probability", color=fg)
    ax.tick_params(colors=fg)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(grid)
    ax.spines[["top", "right"]].set_visible(False)
    ax.yaxis.grid(True, color=grid, linewidth=0.6); ax.set_axisbelow(True)
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------------------------------------
# PDF report
# ------------------------------------------------------------------------------------------------
def make_report(gray, over, res, warn, light):
    path = Path(tempfile.mkdtemp()) / f"knee_oa_report_{time.strftime('%Y%m%d_%H%M%S')}.pdf"
    with PdfPages(path) as pdf:
        fig = plt.figure(figsize=(8.27, 11.69))
        fig.text(0.07, 0.955, "Knee OA KL Grading - Research Report", fontsize=17, weight="bold")
        fig.text(0.07, 0.935, f"Generated {time.strftime('%d %b %Y %H:%M')}  |  MSc research prototype - not for clinical use",
                 fontsize=8.5, color="0.35")
        a1 = fig.add_axes([0.07, 0.62, 0.40, 0.29]); a1.imshow(gray, cmap="gray", vmin=0, vmax=255); a1.set_title("Uploaded radiograph", fontsize=10); a1.axis("off")
        a2 = fig.add_axes([0.53, 0.62, 0.40, 0.29]); a2.imshow(over); a2.set_title(f"Grad-CAM for KL{res['main_grade']}", fontsize=10); a2.axis("off")
        c = {"green": "#1e8e3e", "amber": "#e37400", "red": "#c5221f"}[light[0]]
        lines = [
            (f"Main grade: KL{res['main_grade']}" + ("  (site-calibrated)" if res["site_calibrated"] else ""), 14, "bold", "black"),
            (GRADE_TEXT[res["main_grade"]], 9.5, "normal", "0.2"),
            (f"Plausible range (90% prediction set): {range_text(res['set_grades'])}", 10.5, "normal", "black"),
            (f"Calibrated confidence: {res['confidence']:.0%}   |   Normalised entropy: {res['entropy']:.2f}", 10, "normal", "black"),
            (f"Reliability: {light[1]}. {light[2]}", 10.5, "bold", c),
        ]
        y = 0.575
        for t, fs, wgt, col in lines:
            t = textwrap.fill(t, int(1000 / fs)); fig.text(0.07, y, t, fontsize=fs, weight=wgt, color=col, va="top")
            y -= 0.022 * (t.count("\n") + 1) + 0.008
        if warn:
            fig.text(0.07, y, "Image checks:", fontsize=10, weight="bold", va="top"); y -= 0.025
            for wtxt in warn:
                t = textwrap.fill("- " + wtxt, 120); fig.text(0.09, y, t, fontsize=8.5, va="top")
                y -= 0.018 * (t.count("\n") + 1) + 0.004
        a3 = fig.add_axes([0.10, 0.16, 0.80, max(0.08, y - 0.22)])
        a3.bar(GRADES, res["raw"], color=["#4c78a8" if g != res["main_grade"] else c for g in range(5)])
        a3.set_ylim(0, 1); a3.set_ylabel("Ensemble probability"); a3.set_title("Grade probabilities", fontsize=10)
        for i, v in enumerate(res["raw"]):
            a3.text(i, v + 0.02, f"{v:.2f}", ha="center", fontsize=8)
        disc = ("This output was produced by a research model trained on a public dataset derived from the Osteoarthritis "
                "Initiative. It has not been clinically validated and must not be used for diagnosis or treatment. "
                "Performance can drop substantially on images from other sources.")
        fig.text(0.07, 0.07, textwrap.fill(disc, 125), fontsize=7.5, color="0.35", va="top")
        pdf.savefig(fig); plt.close(fig)
    return str(path)


# ------------------------------------------------------------------------------------------------
# Knee check: reject images that are not a knee radiograph (zero-shot CLIP, runs before any grading)
# ------------------------------------------------------------------------------------------------
GATE_MODEL_ID = os.environ.get("KNEE_GATE_MODEL", "openai/clip-vit-base-patch32")
GATE_MIN_KNEE = float(os.environ.get("KNEE_GATE_MIN", "0.5"))     # below this, the image is rejected
GATE_WARN_KNEE = float(os.environ.get("KNEE_GATE_WARN", "0.75"))  # below this, analysed with a warning
GATE_PROMPTS = {
    "knee X-ray": ["an X-ray of a knee joint", "a knee radiograph showing the femur and tibia",
                   "a close-up X-ray of a single knee joint", "a grayscale radiograph of a knee"],
    "head or skull X-ray": ["an X-ray of a human skull", "a head X-ray", "a lateral skull radiograph"],
    "chest X-ray": ["a chest X-ray", "an X-ray of the lungs and ribs"],
    "hand or wrist X-ray": ["an X-ray of a hand", "a wrist X-ray"],
    "foot or ankle X-ray": ["an X-ray of a foot", "an ankle X-ray"],
    "hip or pelvis X-ray": ["an X-ray of the hip", "a pelvis X-ray"],
    "spine X-ray": ["an X-ray of the spine"],
    "elbow or shoulder X-ray": ["an X-ray of an elbow", "a shoulder X-ray"],
    "dental X-ray": ["a dental X-ray of teeth"],
    "MRI or CT scan": ["an MRI scan", "a CT scan slice"],
    "ordinary photograph": ["a photograph of a person", "a photo of an everyday object", "a photo of a real knee or leg"],
    "document or screenshot": ["a screenshot of text", "a scanned document"],
}
_GATE = {}


def _load_gate():
    if "model" not in _GATE:
        try:
            from transformers import CLIPModel, CLIPProcessor
            _GATE["proc"] = CLIPProcessor.from_pretrained(GATE_MODEL_ID)
            _GATE["model"] = CLIPModel.from_pretrained(GATE_MODEL_ID).eval().to(DEVICE)
            labels, texts = [], []
            for lab, ps in GATE_PROMPTS.items():
                labels += [lab] * len(ps); texts += ps
            _GATE["labels"], _GATE["texts"] = labels, texts
        except Exception as e:                       # the app still works, but says the check is unavailable
            _GATE["model"], _GATE["error"] = None, str(e)
    return _GATE["model"]


def _as_tensor(out):
    """transformers 4.x returns the projected features; 5.x wraps them (pooler_output)."""
    return out if torch.is_tensor(out) else out.pooler_output


@torch.inference_mode()
def _gate_probs(img):
    model, proc = _GATE["model"], _GATE["proc"]
    try:
        if "text_emb" not in _GATE:                    # cached once: the descriptions never change
            t = proc(text=_GATE["texts"], return_tensors="pt", padding=True).to(DEVICE)
            te = _as_tensor(model.get_text_features(**t))
            _GATE["text_emb"] = te / te.norm(dim=-1, keepdim=True)
        pix = proc(images=img, return_tensors="pt")["pixel_values"].to(DEVICE)
        ie = _as_tensor(model.get_image_features(pixel_values=pix))
        ie = ie / ie.norm(dim=-1, keepdim=True)
        logits = model.logit_scale.exp() * ie @ _GATE["text_emb"].T
    except Exception as e:                             # fall back to the plain (slower) call
        print("gate cache path failed, using full call:", e)
        inp = proc(text=_GATE["texts"], images=img, return_tensors="pt", padding=True).to(DEVICE)
        logits = model(**inp).logits_per_image
    return logits.softmax(-1)[0].cpu().numpy()


@torch.inference_mode()
def knee_check(original):
    """Returns dict(status='ok'|'warn'|'reject'|'unavailable', p_knee, best_label, scores)."""
    if _load_gate() is None:
        return dict(status="unavailable", p_knee=float("nan"), best_label="unknown", scores={})
    probs = _gate_probs(original.convert("RGB"))
    scores = {}
    for lab, p in zip(_GATE["labels"], probs):
        scores[lab] = scores.get(lab, 0.0) + float(p)
    p_knee = scores["knee X-ray"]
    best = max(scores, key=scores.get)
    status = "reject" if p_knee < GATE_MIN_KNEE else "warn" if p_knee < GATE_WARN_KNEE else "ok"
    return dict(status=status, p_knee=p_knee, best_label=best, scores=scores)


# ------------------------------------------------------------------------------------------------
# Plain-language layer for people who are not radiologists
# ------------------------------------------------------------------------------------------------
PLAIN = {
    0: ("No signs of osteoarthritis", "The knee looks healthy on this X-ray. The joint space (the gap between the bones, "
        "which shows the cartilage) looks normal, and there are no bony growths."),
    1: ("Possible very early signs", "There may be very early changes, such as a tiny bony growth or slight narrowing of the "
        "joint space, but they are not definite. Even specialists often disagree about this grade."),
    2: ("Mild osteoarthritis", "There are definite small bony growths (osteophytes) at the edges of the joint, and the "
        "joint space may be slightly narrower than normal."),
    3: ("Moderate osteoarthritis", "There are several bony growths and the joint space is clearly narrower, which means "
        "some cartilage has worn away. The bone surfaces may look denser."),
    4: ("Severe osteoarthritis", "The joint space is very narrow or almost gone, with large bony growths and changes in "
        "the shape of the bone ends."),
}
SCALE_COLOURS = ["#2e7d32", "#7cb342", "#f9a825", "#ef6c00", "#c62828"]
TITLE_COLOURS = ["#81c784", "#aed581", "#ffca28", "#ffa726", "#ff7b72"]   # bright, readable on the dark card
SEG_TEXT = ["#fff", "#14210a", "#2b1d00", "#fff", "#fff"]
SHORT = ["no osteoarthritis", "possible early signs", "mild", "moderate", "severe"]
CONF_TITLES = {"green": "Confident result", "amber": "Likely, but not certain",
               "red": "Not certain: a specialist should check"}


def conf_text(res, light):
    """One plain-language statement used everywhere (card, explanation, assistant), so they never disagree."""
    g = res["main_grade"]; p = float(res["raw"][g])
    others = [k for k in res["set_grades"] if k != g]
    lead = f"Most likely {SHORT[g]} (KL{g}, {p:.0%} likely)"
    if light[0] == "green":
        why = f"The AI is fairly sure: {SHORT[g]} (KL{g}, {p:.0%} likely). No other grade fits well."
    elif not others:
        why = f"{lead}, but the image is a bit unusual or the AI is less sure than usual, so treat it with caution."
    else:
        names = " and ".join(f"KL{k}" for k in others)
        why = f"{lead}, but {names} cannot be ruled out."
        if max(res["set_grades"]) - min(res["set_grades"]) >= 3:
            why += " These grades are far apart, which is unusual."
        if light[0] == "red":
            why += " A specialist should look at this X-ray."
    return CONF_TITLES[light[0]], why


def result_card(res, light, gate):
    g = res["main_grade"]; title, text = PLAIN[g]
    cw, cwhy = conf_text(res, light)
    segs = []
    for k in range(5):
        on = k in res["set_grades"]
        border = "3px solid #f0f6fc" if k == g else "1px solid #30363d"
        bg, fg = (SCALE_COLOURS[k], SEG_TEXT[k]) if on else ("#21262d", "#8b949e")
        segs.append(f"<div style='flex:1;text-align:center;padding:10px 2px;background:{bg};"
                    f"border:{border};color:{fg} !important;font-weight:700;font-size:.9em'>"
                    f"{'▼ ' if k == g else ''}KL{k}<div style='font-weight:400;font-size:.78em;color:{fg} !important'>{PLAIN[k][0].split(' ')[0]}"
                    f" · {res['raw'][k]:.0%}"
                    f"</div></div>")
    gate_note = ""
    if gate["status"] == "warn":
        gate_note = ("<div style='margin-top:10px;padding:8px 10px;border-radius:8px;background:#3d2a00;color:#ffd08a !important'>"
                     f"⚠️ This image only partly looks like a knee X-ray (knee check {gate['p_knee']:.0%}). "
                     "Make sure it shows a single knee from the front.</div>")
    elif gate["status"] == "unavailable":
        gate_note = ("<div style='margin-top:10px;padding:8px 10px;border-radius:8px;background:#3d2a00;color:#ffd08a !important'>"
                     "⚠️ The knee check is unavailable right now. Only upload knee X-rays.</div>")
    c = {"green": "#3fb950", "amber": "#f0a33a", "red": "#ff7b72"}[light[0]]
    return f"""
<div class='kcard' style='border:1px solid #30363d;border-radius:14px;padding:18px 20px;background:#161b22;color:#e6edf3 !important'>
  <div style='font-size:.85em;letter-spacing:.06em;text-transform:uppercase;color:#9da7b3 !important'>AI result</div>
  <div style='font-size:1.7em;font-weight:800;margin:4px 0 6px;color:{TITLE_COLOURS[g]} !important'>{title}</div>
  <div style='font-size:1.02em;line-height:1.45;color:#e6edf3 !important'>{text}</div>
  <div style='font-size:.85em;margin-top:8px;color:#9da7b3 !important'>The AI grades X-rays on the <b style='color:#c9d1d9 !important'>KL scale</b> from 0 (healthy) to 4 (severe). Unfamiliar words are explained under <i>What do these words mean?</i></div>
  <div class='kscale' style='display:flex;gap:3px;margin:14px 0 4px'>{''.join(segs)}</div>
  <div style='font-size:.82em;color:#9da7b3 !important'>Kellgren–Lawrence scale. ▼ = the AI's grade (KL{g}, {res['raw'][g]:.0%} likely). Bright boxes = grades that cannot be ruled out; the % shows how likely each one is.</div>
  <div style='display:flex;align-items:center;gap:10px;margin-top:14px'>
    <div style='width:16px;height:16px;border-radius:50%;background:{c};flex:none'></div>
    <div style='color:#e6edf3 !important'><b style='color:{c} !important'>{cw}.</b> {cwhy}</div></div>
  {gate_note}
  <div style='margin-top:14px;font-size:.85em;color:#9da7b3 !important'>This is a research tool, not a diagnosis. Please discuss any
  X-ray and symptoms with a doctor or physiotherapist.</div>
</div>"""


def reject_card(gate):
    what = gate["best_label"]
    return f"""
<div class='kcard' style='border:2px solid #f85149;border-radius:14px;padding:18px 20px;background:#2d1214;color:#e6edf3 !important'>
  <div style='font-size:1.4em;font-weight:800;color:#ff7b72 !important'>This does not look like a knee X-ray</div>
  <div style='margin-top:6px;font-size:1.02em;color:#e6edf3 !important'>The image looks most like: <b>{what}</b>
  (knee check {gate['p_knee']:.0%}). The grading model only works on X-rays of a single knee, so no grade is shown.</div>
  <div style='margin-top:10px;font-size:.92em;color:#e6edf3 !important'>Tip: upload a front-view X-ray of one knee, cropped around the joint.
  If you are sure this is a knee X-ray, tick <i>Skip the knee check</i> under <i>Options</i> and try again.</div>
</div>"""


def plain_heat_caption(res):
    return (f"**Where the AI looked.** Red and yellow areas influenced the grade (KL{res['main_grade']}) the most. "
            "For osteoarthritis they should usually sit on the joint space between the thigh bone and shin bone, and on "
            "the bone edges. The heatmap shows what the AI paid attention to; it is not a medical finding.")


def result_facts(res, light, gate):
    """Compact, JSON-serialisable facts that the assistant is allowed to use."""
    return dict(grade=f"KL{res['main_grade']}", grade_plain=PLAIN[res['main_grade']][0],
                possible_grades=[f"KL{g}" for g in res["set_grades"]],
                probabilities={f"KL{i}": round(float(p), 3) for i, p in enumerate(res["raw"])},
                reliability=". ".join(conf_text(res, light)),
                kl1_possible=bool(1 in res["set_grades"]), knee_check=round(gate["p_knee"], 3) if gate["p_knee"] == gate["p_knee"] else None,
                site_calibrated=res["site_calibrated"])


def template_explanation(f):
    g = int(f["grade"][-1])
    poss = f["possible_grades"]
    lines = [f"**In plain English:** the AI graded this knee as **{f['grade']} – {f['grade_plain'].lower()}**. {PLAIN[g][1]}",
             f"**How sure is it?** {f['reliability']}"]
    if f["kl1_possible"] and g != 1:
        lines.append("**Early changes can't be ruled out:** KL1 (possible very early signs) is one of the grades that still fit.")
    lines.append("**What to do with this:** use it as a talking point, not a diagnosis. A doctor or physiotherapist will "
                 "look at your symptoms, an examination and the X-ray together. If your knee is suddenly very swollen, hot, "
                 "or you cannot put weight on it, seek medical help promptly.")
    return "\n\n".join(lines)


# ------------------------------------------------------------------------------------------------
# GenAI assistant (Hugging Face Inference; grounded on this result only; template fallback)
# ------------------------------------------------------------------------------------------------
LLM_MODELS = [m.strip() for m in os.environ.get(
    "LLM_MODEL", "Qwen/Qwen2.5-7B-Instruct,meta-llama/Llama-3.1-8B-Instruct,mistralai/Mistral-7B-Instruct-v0.3,"
    "Qwen/Qwen2.5-72B-Instruct").split(",") if m.strip()]
HF_TOKEN = (os.environ.get("HF_TOKEN") or "").strip() or None
LLM_STATUS = {"ok": None, "model": None, "reason": "not tried yet"}
SYSTEM_PROMPT = """You are a friendly assistant inside a research app that grades knee X-rays for osteoarthritis
on the Kellgren-Lawrence (KL) scale. You explain results to people who are NOT medical experts.

Rules (follow all of them):
1. Use ONLY the RESULT facts below for anything about this X-ray. Never invent findings, measurements or grades.
2. Never diagnose. Say "the AI graded this X-ray as ..." and NEVER "you have ...". An X-ray grade does not say
   whether someone has pain or how their knee feels.
3. How sure the AI is: use the sentence in "reliability" WORD FOR WORD, then explain it. Do not contradict it.
   Do not quote any confidence percentage. If "possible_grades" lists more than one grade, name them and say these
   are the grades that cannot be ruled out; if they are far apart (for example KL0 and KL4), say that this unusual
   spread is a reason for a specialist to look at the X-ray.
4. Only mention KL1 (doubtful early changes) if "kl1_possible" is true or the grade is KL1.
5. Plain, warm English for a 12-year-old reading level. Keep answers short: at most about 120 words.
6. You may explain general facts about knee osteoarthritis and the KL scale. The heatmap only shows where the AI
   looked; never say it shows disease, damage, or where osteoarthritis is.
7. Never recommend medicines, doses, injections or surgery, and never say whether treatment is needed.
   Suggest discussing the result with a doctor or physiotherapist.
8. If the person mentions severe pain, a hot or very swollen knee, fever, an injury, or being unable to bear weight,
   tell them to seek medical help promptly.
9. If asked about anything unrelated to knees, X-rays or this result, politely say you can only help with this result.

RESULT facts (JSON):
{facts}"""
_LLM = {}


def _llm():
    if "client" not in _LLM:
        if not HF_TOKEN:
            _LLM["client"] = None
            LLM_STATUS.update(ok=False, reason="no HF_TOKEN secret found in the Space settings")
        else:
            try:
                from huggingface_hub import InferenceClient
                try:
                    _LLM["client"] = InferenceClient(provider="auto", token=HF_TOKEN, timeout=25)
                except TypeError:                     # older huggingface_hub without providers
                    _LLM["client"] = InferenceClient(token=HF_TOKEN, timeout=25)
            except Exception as e:
                _LLM["client"] = None
                LLM_STATUS.update(ok=False, reason=f"could not start the client: {e}")
    return _LLM["client"]


def _clean(text):
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)   # some models emit hidden reasoning
    return text.strip()


def llm_reply(facts, history, question):
    client = _llm()
    if client is None:
        return None
    msgs = [{"role": "system", "content": SYSTEM_PROMPT.format(facts=json.dumps(facts, indent=1))}]
    msgs += [{"role": m["role"], "content": m["content"]} for m in history[-8:] if m["role"] in ("user", "assistant")]
    msgs.append({"role": "user", "content": question})
    bad = _LLM.setdefault("bad", set())                # models that failed before are tried last
    models = ([LLM_STATUS["model"]] if LLM_STATUS["ok"] else []) + \
             [m for m in LLM_MODELS if m != LLM_STATUS["model"] and m not in bad] + [m for m in LLM_MODELS if m in bad]
    errors = []
    for model in models[:3]:
        try:
            out = client.chat_completion(msgs, model=model, max_tokens=260, temperature=0.2)
            text = _clean(out.choices[0].message.content)
            if text:
                bad.discard(model)
                LLM_STATUS.update(ok=True, model=model, reason="connected")
                return text
        except Exception as e:
            msg = str(e).splitlines()[0][:160]
            print(f"LLM error ({model}): {msg}")
            bad.add(model)
            errors.append(f"{model.split('/')[-1]}: {msg}")
            if any(k in msg for k in ("401", "Invalid", "invalid credentials", "Unauthorized")):
                break                                  # a bad token fails for every model
    LLM_STATUS.update(ok=False, reason="; ".join(errors)[:400] or "no reply")
    return None


def llm_status_note():
    if LLM_STATUS["ok"]:
        return ""
    return (f"\n\n<sub>ℹ️ Pre-written explanation: the generative AI assistant is not connected "
            f"({LLM_STATUS['reason']}).</sub>")


FAQ = {
    "heatmap": "The heatmap shows which parts of the X-ray influenced the AI's grade the most (red and yellow). For "
               "osteoarthritis these should usually be the joint space and the bone edges. It shows where the AI looked, not "
               "a medical finding.",
    "sure": "The coloured dot and the bright boxes on the scale show how sure the AI is. The percentage on each box is how "
            "likely that grade is. One bright box means one grade fits well; several bright boxes mean other grades "
            "cannot be ruled out.",
    "kl": "The Kellgren-Lawrence (KL) scale grades knee osteoarthritis on X-rays from 0 (none) to 4 (severe), based on bony "
          "growths (osteophytes) and narrowing of the joint space.",
    "doctor": "Useful questions for a doctor or physiotherapist: How do my symptoms fit with the X-ray? What can I do to keep "
              "my knee strong and moving? What signs should make me come back sooner?",
}


def fallback_reply(facts, question):
    q = question.lower()
    if any(w in q for w in ("heat", "colour", "color", "red", "map")):
        return FAQ["heatmap"]
    if any(w in q for w in ("sure", "confiden", "accura", "trust", "reliab")):
        return FAQ["sure"] + f" For this X-ray: {facts['reliability']}"
    if any(w in q for w in ("kl", "scale", "grade", "mean")):
        g = int(facts["grade"][-1])
        return FAQ["kl"] + f" This X-ray was graded {facts['grade']}: {PLAIN[g][1]}"
    if any(w in q for w in ("doctor", "ask", "next", "do now", "treat")):
        return FAQ["doctor"]
    return ("The AI assistant is not connected right now, so I can only answer common questions: what the grade means, "
            "what the heatmap shows, how sure the AI is, and what to ask a doctor.")


def explain_result(facts):
    if not facts:
        return ""
    text = llm_reply(facts, [], "Explain this result in plain English in EXACTLY three short paragraphs (two or three sentences "
                                "each, about 110 words in total), each starting on a new line with one of these bold "
                                "lead-ins: **What the AI found:**, **How sure the AI is:**, **What to discuss with a "
                                "doctor:**. No other paragraphs or headings. Follow every rule, especially rules 2, 3 and 6.")
    if text:
        return (text + f"\n\n<sub>Written by a generative AI model ({LLM_STATUS['model'].split('/')[-1]}) from the result "
                       "above. It can make mistakes.</sub>")
    return template_explanation(facts) + llm_status_note()


def chat(question, history, facts):
    history = history or []
    if not question or not question.strip():
        return "", history
    if not facts:
        history += [{"role": "user", "content": question},
                    {"role": "assistant", "content": "Please analyse a knee X-ray first, then ask me about the result."}]
        return "", history
    answer = llm_reply(facts, history, question) or fallback_reply(facts, question)
    history += [{"role": "user", "content": question}, {"role": "assistant", "content": answer}]
    return "", history



# ------------------------------------------------------------------------------------------------
# Feedback (no image or personal data is recorded: only the grade, the rating and the time)
# ------------------------------------------------------------------------------------------------
FEEDBACK_FILE = Path(os.environ.get("KNEE_FEEDBACK_FILE", HERE / "feedback.csv"))
FEEDBACK_RESET = gr.update(visible=False, value="**Was this result and explanation helpful?**")
FEEDBACK_HIDE = gr.update(visible=False)


def record_feedback(kind, target, value, facts):
    row = dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), kind=kind, target=target, rating=value,
               grade=(facts or {}).get("grade"), reliability=(facts or {}).get("reliability"))
    print("FEEDBACK", json.dumps(row))                      # also visible in the Space logs
    try:
        new = not FEEDBACK_FILE.exists()
        with open(FEEDBACK_FILE, "a") as fh:
            if new:
                fh.write(",".join(row) + "\n")
            fh.write(",".join(str(v).replace(",", ";") for v in row.values()) + "\n")
    except Exception as e:
        print("feedback not saved:", e)


def rate_result(value, facts):
    if not facts:
        return gr.update()
    record_feedback("result", "explanation", value, facts)
    return gr.update(value="**Thank you for your feedback!** 🙏")


def rate_answer(data: gr.LikeData, facts):
    record_feedback("chat", (data.value or "")[:80] if isinstance(data.value, str) else "answer",
                    "up" if data.liked else "down", facts)



# ------------------------------------------------------------------------------------------------
# Federated learning explainer (results from the project write-up, validation set, mean ± SD over 3 seeds)
# ------------------------------------------------------------------------------------------------
FL_RESULTS = {
    "S1": {"FedAvg": (0.785, 0.008, 0.331, 0.008), "FedProx": (0.787, 0.004, 0.307, 0.039),
           "FedNova": (0.792, 0.010, 0.423, 0.124), "RA-FL-loss": (0.786, 0.006, 0.353, 0.096),
           "RA-FL-bal": (0.792, 0.006, 0.355, 0.072)},
    "S2": {"FedAvg": (0.769, 0.019, 0.370, 0.137), "FedProx": (0.772, 0.011, 0.298, 0.100),
           "FedNova": (0.787, 0.008, 0.453, 0.098), "RA-FL-loss": (0.763, 0.017, 0.255, 0.212),
           "RA-FL-bal": (0.771, 0.007, 0.351, 0.148)},
    "S3": {"FedAvg": (0.792, 0.013, 0.383, 0.158), "FedProx": (0.784, 0.014, 0.394, 0.102),
           "RA-FL-loss": (0.787, 0.008, 0.362, 0.078), "RA-FL-bal": (0.782, 0.011, 0.431, 0.152)},
}
FL_SCENARIOS = {
    "S1 · hospitals see different mixes of grades": ("S1", "Moderate label skew: each hospital has a different mix of "
        "KL grades (Dirichlet α = 0.5), as real hospitals with different patients would."),
    "S2 · very different hospitals": ("S2", "Extreme label skew (α = 0.1): some hospitals see almost only one or two "
        "grades. This is the hardest case for federated learning."),
    "S3 · one hospital labels carelessly": ("S3", "As S1, but one hospital's labels were moved to a neighbouring grade "
        "30% of the time, to test whether the server can cope with one unreliable site."),
}
FL_METRICS = {"Agreement with graders (QWK)": 0, "Early-OA detection (KL1 recall)": 2}

FL_DIAGRAM = """<svg viewBox='0 0 720 280' role='img' aria-label='Four hospitals train locally and send only model
updates to a server, which combines them into one global model and sends it back. X-rays never leave the hospitals.'
style='width:100%;max-width:760px;display:block;margin:6px auto'>
<defs><marker id='ar' viewBox='0 0 10 10' refX='9' refY='5' markerWidth='7' markerHeight='7' orient='auto'>
<path d='M0,0 L10,5 L0,10 z' fill='#79b8ff'/></marker>
<marker id='ag' viewBox='0 0 10 10' refX='9' refY='5' markerWidth='7' markerHeight='7' orient='auto'>
<path d='M0,0 L10,5 L0,10 z' fill='#3fb950'/></marker></defs>
<rect x='270' y='14' width='180' height='62' rx='12' fill='#1f2a44' stroke='#79b8ff'/>
<text x='360' y='40' text-anchor='middle' fill='#e6edf3' font-size='15' font-weight='700'>Central server</text>
<text x='360' y='60' text-anchor='middle' fill='#9da7b3' font-size='12'>combines updates</text>
""" + "".join(
    f"""<rect x='{x}' y='176' width='150' height='70' rx='12' fill='#161b22' stroke='#30363d'/>
<text x='{x+75}' y='202' text-anchor='middle' fill='#e6edf3' font-size='14' font-weight='700'>🏥 Hospital {n}</text>
<text x='{x+75}' y='222' text-anchor='middle' fill='#9da7b3' font-size='11'>X-rays stay here 🔒</text>
<text x='{x+75}' y='238' text-anchor='middle' fill='#9da7b3' font-size='11'>trains locally</text>
<line x1='{x+60}' y1='174' x2='{330+(n-2.5)*14}' y2='80' stroke='#79b8ff' stroke-width='1.6' marker-end='url(#ar)'/>
<line x1='{390+(n-2.5)*14}' y1='80' x2='{x+92}' y2='174' stroke='#3fb950' stroke-width='1.6' stroke-dasharray='5 4' marker-end='url(#ag)'/>"""
    for n, x in zip(range(1, 5), (14, 192, 378, 556))) + """
<line x1='150' y1='262' x2='182' y2='262' stroke='#79b8ff' stroke-width='2' marker-end='url(#ar)'/>
<text x='190' y='266' fill='#c9d1d9' font-size='12'>model updates (numbers only, no X-rays)</text>
<line x1='500' y1='262' x2='532' y2='262' stroke='#3fb950' stroke-width='2' stroke-dasharray='5 4' marker-end='url(#ag)'/>
<text x='540' y='266' fill='#c9d1d9' font-size='12'>improved shared model</text>
</svg>"""

FL_INTRO = """**Federated learning (FL)** lets several hospitals train one AI model together **without sharing patient X-rays**.
Each hospital trains a copy of the model on its own images and sends back only the *changes to the model's numbers*.
A central server averages these updates into a better shared model and sends it back, round after round (30 rounds here)."""

FL_FINDINGS = """
| What I tested | What I found |
|---|---|
| **Accuracy cost of FL** | The best federated model scored about **0.04 lower QWK** than a matched model trained on all data in one place (difference −0.044, 95% CI −0.058 to −0.031), so it was **not** as good as central training (hypothesis H3 not supported). |
| **Which FL method works best** | **FedNova** was the most consistent, especially when hospitals were very different. All methods were within 0.03 QWK of each other. |
| **My method, RA-FL** | Weighting hospitals by reliability (RA-FL-bal) improved early-OA (KL1) detection by **9.2 points only when one hospital labelled carelessly** (S3), not in the other scenarios (H2 not supported). |
| **Privacy** | A membership-inference attack (guessing whether an image was used in training) worked slightly on the central models (AUC 0.58) but was **close to guessing** on the federated ones (≈ 0.52; 0.5 = pure guessing). **Secure aggregation** hid each hospital's update from the server at no cost in accuracy. |
| **Real OAI sites** | Re-running FL with the 5 real OAI recruitment sites (one seed) gave QWK 0.782, close to the moderate-skew scenario: real sites were less different than my hardest simulation. |

**Why this checker uses the centrally trained model:** it is more accurate. Federated learning shows how hospitals
could build such a model *together* in future without pooling patient data.

<sub>Results from the project's pre-registered study (validation set of 826 images, mean ± SD over three seeds; real-site
run single-seed). Hospitals were simulated from one dataset; reduced attack success is not a formal privacy guarantee
such as differential privacy.</sub>"""


def fl_chart(scenario_label, metric_label):
    key, _ = FL_SCENARIOS[scenario_label]
    k = FL_METRICS[metric_label]
    data = FL_RESULTS[key]
    names = list(data)
    vals = np.array([data[n][k] for n in names]); sds = np.array([data[n][k + 1] for n in names])
    bg, fg, grid = "#0d1117", "#e6edf3", "#30363d"
    fig, ax = plt.subplots(figsize=(9, 2.9), facecolor=bg); ax.set_facecolor(bg)
    best = int(vals.argmax())
    cols = ["#79c0ff" if i == best else "#388bfd" for i in range(len(names))]
    ax.bar(names, vals, yerr=sds, color=cols, ecolor="#9da7b3", capsize=4)
    for i, (v, sd) in enumerate(zip(vals, sds)):
        ax.text(i, v + sd + 0.01, f"{v:.3f}", ha="center", fontsize=9, color=fg)
    if k == 0:
        ax.set_ylim(0.70, 0.84); ax.set_ylabel("QWK (higher = better)", color=fg)
    else:
        ax.set_ylim(0, 0.75); ax.set_ylabel("KL1 recall (higher = better)", color=fg)
    ax.tick_params(colors=fg)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(grid)
    ax.spines[["top", "right"]].set_visible(False)
    ax.yaxis.grid(True, color=grid, linewidth=0.6); ax.set_axisbelow(True)
    fig.tight_layout()
    return fig


def fl_caption(scenario_label, metric_label):
    key, text = FL_SCENARIOS[scenario_label]
    data = FL_RESULTS[key]; k = FL_METRICS[metric_label]
    top = max(data[n][k] for n in data)
    winners = [n for n in data if abs(data[n][k] - top) < 1e-9]
    best = " and ".join(winners) + (" (tied)" if len(winners) > 1 else "")
    extra = (" KL1 recall varied a lot between training runs (the error bars), so small gaps are not meaningful."
             if k == 2 else " All methods were close: differences under 0.03 QWK.")
    return f"**{key}:** {text}  \nHighest here: **{best}**.{extra}"

# ------------------------------------------------------------------------------------------------
# Analyse
# ------------------------------------------------------------------------------------------------
def analyse(image, explain, use_site, skip_gate, site):
    if image is None:
        raise gr.Error("Please upload a knee X-ray image.")
    original = image if isinstance(image, Image.Image) else Image.open(image)
    gate = knee_check(original) if not skip_gate else dict(status="skipped", p_knee=float("nan"), best_label="(skipped)", scores={})
    if gate["status"] == "reject":
        gate_md = "### Knee check\n" + "\n".join(f"- {k}: {v:.1%}" for k, v in sorted(gate["scores"].items(), key=lambda kv: -kv[1])[:5])
        return (reject_card(gate), None, "", None, "", gate_md, None, None, None, "", [], None, FEEDBACK_HIDE)
    load_models()
    gray = to_gray224(original)
    raw = ensemble_probs(prepare_xray(original))[0]
    res = reliability(raw, site if (use_site and site) else None)
    warn = image_checks(original, gray, res["entropy"])
    if gate["status"] == "warn":
        warn.append(f"The knee check is unsure that this is a knee X-ray ({gate['p_knee']:.0%}); it looks most like: {gate['best_label']}.")
    light = traffic_light(res, warn)
    target = res["main_grade"] if explain == "Predicted grade" else int(explain[-1])

    md = [f"## Main grade: KL{res['main_grade']}" + (" *(site-calibrated)*" if res["site_calibrated"] else ""),
          f"{GRADE_TEXT[res['main_grade']]}",
          f"**Plausible range (90% prediction set):** {range_text(res['set_grades'])}",
          f"**Calibrated confidence:** {res['confidence']:.0%}  |  **Normalised entropy:** {res['entropy']:.2f} (0 = certain, 1 = uniform)"]
    if res["argmax_grade"] != res["main_grade"]:
        md.append(f"**Most probable single grade:** KL{res['argmax_grade']} (the main grade uses the original ordinal decoder).")
    if 1 in res["set_grades"] and res["main_grade"] != 1:
        note = f" (development KL1 recall {DEV_KL1_RECALL:.0%})" if DEV_KL1_RECALL is not None else ""
        md.append(f"**Early OA cannot be excluded:** KL1 is in the plausible range, and this decoder rarely outputs KL1{note}.")
    if gate["status"] not in ("skipped", "unavailable"):
        md.append(f"**Knee check:** {gate['p_knee']:.0%} knee X-ray (most likely: {gate['best_label']}).")
    warn_md = ("### Image checks\n" + "\n".join(f"- {w}" for w in warn)) if warn else "### Image checks\nNo issues found."
    table = pd.DataFrame({"Grade": GRADES, "Ensemble probability": np.round(res["raw"], 4),
                          "Temperature-calibrated": np.round(res["calibrated"], 4),
                          "In prediction set": ["yes" if i in res["set_grades"] else "" for i in range(5)]})
    facts = result_facts(res, light, gate)
    job = dict(original=original, gray=gray, res=res, warn=warn, light=light, target=target)
    return (result_card(res, light, gate), None, "*Drawing the heatmap…*", prob_chart(res), "\n\n".join(md),
            warn_md, table, None, facts, "*Writing a plain-English explanation…*", [], job, FEEDBACK_RESET)


def make_heatmap(job):
    """Stage 2: Grad-CAM and the PDF report, after the grade is already on screen."""
    if not job:
        return None, "", None
    over = overlay(job["gray"], gradcam(prepare_xray(job["original"]), job["target"]))
    report = make_report(job["gray"], over, job["res"], job["warn"], job["light"])
    return over, plain_heat_caption(job["res"]), report


# ------------------------------------------------------------------------------------------------
# Site calibration tab (refits the grade boundaries and the prediction-set threshold on local labels)
# ------------------------------------------------------------------------------------------------
def confusion(y, p):
    cm = np.zeros((5, 5))
    np.add.at(cm, (np.asarray(y, int), np.asarray(p, int)), 1)
    return cm


def qwk(y, p):
    cm = confusion(y, p); n = cm.sum(); i = np.arange(5)
    W = (i[:, None] - i[None, :]) ** 2 / 16
    E = np.outer(cm.sum(1), cm.sum(0)) / max(n, 1)
    return 1 - (W * cm).sum() / max((W * E).sum(), 1e-12)


def tune_cuts(P, y, passes=3, grid=61):
    cuts = np.array([.5, 1.5, 2.5, 3.5]); ev = P @ np.arange(5)
    for _ in range(passes):
        for k in range(4):
            lo = cuts[k - 1] + .05 if k > 0 else -.5
            hi = cuts[k + 1] - .05 if k < 3 else 4.5
            best, bc = -np.inf, cuts[k]
            for c in np.linspace(lo, hi, grid):
                t = cuts.copy(); t[k] = c
                s = qwk(y, np.digitize(ev, t))
                if s > best:
                    best, bc = s, c
            cuts[k] = bc
    return cuts


def fit_qhat(P, y, alpha=ALPHA):
    s = np.sort(aps_scores(P)[np.arange(len(y)), y]); n = len(s)
    k = min(n, int(np.ceil((n + 1) * (1 - alpha))))
    return float(s[k - 1])


def summarise(y, pred, sets):
    cm = confusion(y, pred)
    kl1 = cm[1, 1] / cm[1].sum() if cm[1].sum() else float("nan")
    return dict(QWK=qwk(y, pred), Accuracy=float((y == pred).mean()), KL1_recall=kl1,
                Coverage=float(sets[np.arange(len(y)), y].mean()), Mean_set_size=float(sets.sum(1).mean()))


def read_labelled_zip(path):
    imgs, ys = [], []
    with zipfile.ZipFile(path) as z:
        names = [n for n in z.namelist() if not n.endswith("/") and not Path(n).name.startswith(".")]
        labels = {}
        csvs = [n for n in names if n.lower().endswith(".csv")]
        if csvs:
            df = pd.read_csv(io.BytesIO(z.read(csvs[0])))
            labels = {Path(str(f)).name: int(g) for f, g in zip(df.iloc[:, 0], df.iloc[:, 1])}
        for n in names:
            if not n.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")):
                continue
            g = labels.get(Path(n).name)
            if g is None:
                m = re.search(r"(?:^|/)(?:kl)?([0-4])/", n.lower())
                g = int(m.group(1)) if m else None
            if g is None or not 0 <= g <= 4:
                continue
            imgs.append(Image.open(io.BytesIO(z.read(n))).copy()); ys.append(g)
    return imgs, np.asarray(ys, int)


def calibrate(zfile, progress=gr.Progress()):
    if zfile is None:
        raise gr.Error("Upload a .zip of labelled radiographs first.")
    load_models()
    imgs, y = read_labelled_zip(zfile if isinstance(zfile, str) else zfile.name)
    if len(y) < 30:
        raise gr.Error(f"Found {len(y)} labelled images; at least 30 are needed (50 or more recommended).")
    if len(y) > 400:
        idx = np.random.default_rng(0).choice(len(y), 400, replace=False); imgs = [imgs[i] for i in idx]; y = y[idx]
    P = []
    for i in progress.tqdm(range(0, len(imgs), 16), desc="Grading uploaded images"):
        P.append(ensemble_probs(torch.cat([prepare_xray(im) for im in imgs[i:i + 16]])))
    P = np.concatenate(P)
    before = summarise(y, decode_cuts(P, CUTS), aps_sets(P, QHAT))
    folds = np.random.default_rng(42).permutation(len(y)) % 5          # honest estimate: fit on 4/5, score the rest
    pred, sets = np.zeros(len(y), int), np.zeros((len(y), 5), bool)
    for f in range(5):
        tr, te = folds != f, folds == f
        pred[te] = decode_cuts(P[te], tune_cuts(P[tr], y[tr]))
        sets[te] = aps_sets(P[te], fit_qhat(P[tr], y[tr]))
    after = summarise(y, pred, sets)
    site = dict(cuts=tune_cuts(P, y).tolist(), qhat=fit_qhat(P, y), n=int(len(y)))
    fmt = lambda v: "n/a (no KL1 images)" if v != v else round(float(v), 3)
    rows = [dict(Metric=k.replace("_", " "), **{"Original model": fmt(before[k]), "After site calibration": fmt(after[k])})
            for k in before]
    dist = ", ".join(f"KL{g}: {int((y == g).sum())}" for g in range(5))
    msg = (f"### Calibrated on {len(y)} images ({dist})\n"
           f"'After' values are cross-validated within your images (fitted on four fifths, scored on the rest), so they are "
           f"not inflated by testing on the calibration images. Tick **Use site calibration** on the Analyse tab to apply "
           f"the new grade boundaries and prediction-set threshold. The networks themselves are not changed.")
    return msg, pd.DataFrame(rows), site, gr.update(value=True, interactive=True)


# ------------------------------------------------------------------------------------------------
# Interface
# ------------------------------------------------------------------------------------------------
def about_md():
    fl = FIRST_LOOK.get("metrics", {})
    perf = (f"accuracy {fl['accuracy']:.1%}, QWK {fl['qwk']:.3f}, mean absolute grade error {fl.get('grade_mae', float('nan')):.3f}"
            if fl else "see project report")
    kl1 = f"{DEV_KL1_RECALL:.1%}" if DEV_KL1_RECALL is not None else "low"
    return f"""
### Model card

**What it does.** Grades a single knee radiograph on the Kellgren-Lawrence scale (KL0-KL4) and reports how reliable that grade is.

**Model.** Ensemble of ten networks (five ConvNeXt-Tiny, five EfficientNetV2-S; one per cross-validation fold), averaged with
horizontal-flip test-time augmentation. The main grade uses the original ordinal decoder (cut-points on the expected grade).

**Data.** Public knee radiograph dataset derived from the Osteoarthritis Initiative (OAI), patient-grouped five-fold cross-validation.

**Internal test performance (1,656 images).** {perf}.

**Reliability outputs.** Temperature-scaled confidence and a review flag, and a 90% prediction set (APS conformal method), both fitted
on development data only. Heatmaps are Grad-CAM; for speed the app averages them over one network of each
architecture (the grade itself always uses all ten).

**Known limitations.**
- KL1 (doubtful early OA) is rarely output by the main decoder (development KL1 recall {kl1}). The project's decoder study showed that
  accuracy-tuned cut-points suppress KL1; the app therefore warns when KL1 is in the plausible range.
- In the project's external evaluation, the final research model's QWK fell from 0.86 to 0.67 on an independent dataset and prediction-set
  coverage fell from 96% to 71%. This original model was not tested externally. Use the image checks and site calibration.
- The research report's final model is a Swin Transformer seed ensemble; this app keeps the original model.
- Heatmaps show where the networks responded, not a clinical explanation.

**Not a medical device. Not for diagnosis or treatment.**
"""


ABOUT_EXTRA = """
### Knee check and AI assistant

**Knee check.** Before grading, a general-purpose image–text model (CLIP) compares the upload with descriptions of
knee X-rays and of other images (head, chest, hand, spine and other X-rays, scans, photos, documents). If the image does
not look like a knee X-ray, no grade is shown. The check can make mistakes, so very unusual knee X-rays may be rejected
and the option *Skip the knee check* is available.

**Privacy.** Uploaded images are processed to produce the result and are not deliberately stored or shared by the
app; the AI assistant receives only the numbers shown on screen, never the image. Do not upload images containing
names or other personal details, and do not use the prototype for confidential patient data.

**AI assistant.** A generative language model writes the plain-English explanation and answers questions. It is only
given the numbers shown on screen (grade, plausible grades, probabilities, confidence), and is instructed not to diagnose
or recommend treatment. If it is not available, the app uses fixed, pre-written explanations instead.
"""

CSS = """
.kcard, .kcard b, .kcard i, .kcard div {color: #e6edf3}
.gradio-container {max-width: 1180px !important}
#steps {display:flex; gap:10px; margin: 4px 0 8px}
#steps .s {flex:1; padding:10px 12px; border-radius:10px; background:#161b22; border:1px solid #30363d; font-size:.92em; color:#e6edf3}
#steps b {color:#79b8ff}
@media (max-width: 700px) {
  #steps {flex-wrap: wrap}
  #steps .s {flex: 1 1 calc(50% - 10px)}
  .kscale > div {font-size: .72em !important; padding: 8px 1px !important}
  .kcard {padding: 14px 14px !important}
  .gradio-container h1 {font-size: 1.5em !important}
}
"""
STEPS = """<div id='steps'>
<div class='s'><b>1. Upload</b><br>a front-view X-ray of one knee</div>
<div class='s'><b>2. Analyse</b><br>the grade appears first, then the heatmap</div>
<div class='s'><b>3. Read</b><br>the result in plain English</div>
<div class='s'><b>4. Ask</b><br>the AI anything in the <i>Ask the AI</i> tab</div></div>"""
PRIVACY = ("<div style='margin:0 0 10px;padding:9px 12px;border-radius:10px;background:#1c2128;border:1px solid #30363d;"
           "color:#c9d1d9;font-size:.88em'>🔒 <b style='color:#e6edf3'>Privacy:</b> before uploading, crop or remove names, "
           "dates of birth, hospital numbers and any other personal details from the image. The image is only used to "
           "produce this result and is not saved to any database, although temporary copies exist while the app runs. "
           "This research prototype is not suitable "
           "for confidential patient data.</div>")
GLOSSARY = """
- **Osteoarthritis (OA):** wear of the cartilage that cushions the joint, often with changes in the bone around it.
- **KL scale (Kellgren–Lawrence):** the standard way doctors grade knee OA on X-rays, from **KL0** (none) to **KL4** (severe).
- **Joint space:** the dark gap between the thigh bone and shin bone on the X-ray. It is filled by cartilage, which
  does not show on X-rays, so a narrower gap suggests thinner cartilage.
- **Osteophytes:** small bony growths at the edges of the joint, sometimes called bone spurs.
- **Sclerosis:** bone that looks whiter (denser) than normal next to the joint.
- **Heatmap:** a colour overlay showing which parts of the image the AI paid most attention to (red = most).
- **"Cannot be ruled out":** the AI's 90% prediction set. The true grade is very likely one of the bright boxes.
"""
SCROLL_TO_RESULT = """() => {
  if (window.innerWidth < 800) {
    const el = document.getElementById('result-card');
    if (el) el.scrollIntoView({behavior: 'smooth', block: 'start'});
  }
}"""
UPLOAD_TIPS = """<div style='margin:6px 0 4px;padding:10px 12px;border-radius:10px;background:#161b22;border:1px solid #30363d;
color:#c9d1d9;font-size:.86em;line-height:1.5'>
<b style='color:#e6edf3'>📷 Which image works best?</b>
<div style='display:flex;gap:14px;flex-wrap:wrap;margin-top:4px'>
<div style='flex:1;min-width:210px'>
<span style='color:#3fb950'>✔ Do</span><br>
• one knee, seen from the front<br>
• cropped around the joint<br>
• the original image file (PNG or JPG) or a clear screenshot</div>
<div style='flex:1;min-width:210px'>
<span style='color:#ff7b72'>✘ Avoid</span><br>
• both knees in one image (crop to one)<br>
• side views, MRI or CT scans<br>
• phone photos of a screen or film (glare and angles)<br>
• names, dates or hospital numbers on the image</div></div></div>"""


def find_examples():
    """Example images from examples/ (Space root) or models/examples/; optional credits in CREDITS.md or credits.txt."""
    for d in (HERE / "examples", MODEL_DIR / "examples"):
        if d.is_dir():
            files = [str(p) for p in sorted(d.iterdir()) if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp")]
            if files:
                credit = next((d / n for n in ("CREDITS.md", "credits.md", "credits.txt") if (d / n).exists()), None)
                text = credit.read_text().strip() if credit else ""
                return files, (f"<sub>Example image credits: {text}</sub>" if text else "")
    return [], ""


PLACEHOLDER = ("<div style='border:1px dashed #30363d;border-radius:14px;padding:28px;text-align:center;color:#9da7b3'>"
               "Your result will appear here.</div>")
SUGGESTIONS = ["What does my result mean?", "What is the heatmap showing?", "How sure is the AI?",
               "What could I ask my doctor?"]

FORCE_DARK = """() => {
  const u = new URL(window.location.href);
  if (u.searchParams.get('__theme') !== 'dark') { u.searchParams.set('__theme', 'dark'); window.location.replace(u.href); }
}"""

with gr.Blocks(title="Knee OA Checker - Research Prototype", css=CSS, theme=gr.themes.Soft(), js=FORCE_DARK) as demo:
    site_state, facts_state, job_state = gr.State(None), gr.State(None), gr.State(None)
    gr.Markdown("# 🦴 Knee Osteoarthritis X-ray Checker  ·  v2\n"
                "An explainable AI that grades knee osteoarthritis on X-rays and explains the result in plain English.  "
                "·  **Research prototype, not a medical diagnosis.**")
    with gr.Tabs():
        with gr.Tab("🦵 Check an X-ray"):
            gr.HTML(STEPS)
            gr.HTML(PRIVACY)
            with gr.Row():
                with gr.Column(scale=5):
                    img = gr.Image(label="Knee X-ray (one knee, front view)", type="pil", sources=["upload", "clipboard"], height=330)
                    btn = gr.Button("Analyse X-ray", variant="primary", size="lg")
                    gr.HTML(UPLOAD_TIPS)
                    ex_files, ex_credits = find_examples()
                    if ex_files:
                        gr.Examples(ex_files, inputs=img, label="No X-ray to hand? Try an example (click one, then Analyse)",
                                    examples_per_page=8)
                        if ex_credits:
                            gr.Markdown(ex_credits)
                    with gr.Accordion("Options", open=False):
                        explain = gr.Dropdown(["Predicted grade"] + GRADES, value="Predicted grade", label="Heatmap explains")
                        use_site = gr.Checkbox(label="Use site calibration", value=False, interactive=False)
                        skip_gate = gr.Checkbox(label="Skip the knee check (only if you are sure this is a knee X-ray)", value=False)
                    heat = gr.Image(label="Where the AI looked (heatmap)", height=330, interactive=False)
                    heat_caption = gr.Markdown()
                with gr.Column(scale=6):
                    card = gr.HTML(PLACEHOLDER, elem_id="result-card")
                    with gr.Accordion("📖 What do these words mean?", open=False):
                        gr.Markdown(GLOSSARY)
                    with gr.Tabs():
                      with gr.Tab("📝 Meaning"):
                        explanation = gr.Markdown("*Your explanation will appear here after you analyse an X-ray.*")
                        with gr.Row(visible=True):
                            fb_text = gr.Markdown(visible=False)
                        with gr.Row():
                            fb_up = gr.Button("👍 Helpful", size="sm", visible=False)
                            fb_down = gr.Button("👎 Not helpful", size="sm", visible=False)
                      with gr.Tab("💬 Ask the AI"):
                        gr.Markdown("Ask anything about this result. The assistant only uses the result above and "
                                    "cannot give medical advice.")
                        chatbot = gr.Chatbot(type="messages", height=320, show_label=False,
                                             placeholder="Ask a question about your result, or tap a suggestion below.")
                        with gr.Row():
                            q = gr.Textbox(placeholder="e.g. What does KL2 mean for me?", show_label=False, scale=5)
                            send = gr.Button("Send", scale=1)
                        with gr.Row():
                            sugg = [gr.Button(s, size="sm") for s in SUGGESTIONS]
            with gr.Accordion("Technical details (for clinicians and researchers)", open=False):
                with gr.Row():
                    with gr.Column():
                        gr.Markdown("**Grade probabilities.** Brightest bar = the AI's grade · blue = grades still possible "
                                    "(90% prediction set) · grey = unlikely.")
                        probs = gr.Plot(show_label=False)
                    with gr.Column():
                        summary = gr.Markdown()
                        checks = gr.Markdown()
                table = gr.Dataframe(label="Details", interactive=False)
                report = gr.File(label="Download PDF report")

            show_fb = lambda f: (gr.update(visible=bool(f)), gr.update(visible=bool(f)), gr.update(visible=bool(f)))
            graded = btn.click(analyse, [img, explain, use_site, skip_gate, site_state],
                               [card, heat, heat_caption, probs, summary, checks, table, report, facts_state, explanation,
                                chatbot, job_state, fb_text], concurrency_limit=1)
            # after the grade, these run side by side, so a slow AI explanation never holds up the heatmap
            graded.then(None, None, None, js=SCROLL_TO_RESULT)
            graded.then(make_heatmap, [job_state], [heat, heat_caption, report], concurrency_limit=2)
            graded.then(explain_result, [facts_state], [explanation], concurrency_limit=4
                        ).then(show_fb, [facts_state], [fb_up, fb_down, fb_text])
            fb_up.click(lambda f: rate_result("up", f), [facts_state], [fb_text]).then(
                lambda: (gr.update(visible=False), gr.update(visible=False)), None, [fb_up, fb_down])
            fb_down.click(lambda f: rate_result("down", f), [facts_state], [fb_text]).then(
                lambda: (gr.update(visible=False), gr.update(visible=False)), None, [fb_up, fb_down])
            chatbot.like(rate_answer, [facts_state], None)
            q.submit(chat, [q, chatbot, facts_state], [q, chatbot])
            send.click(chat, [q, chatbot, facts_state], [q, chatbot])
            for b, s in zip(sugg, SUGGESTIONS):
                b.click(lambda h, f, s=s: chat(s, h, f), [chatbot, facts_state], [q, chatbot])
        with gr.Tab("🔒 Federated learning"):
            gr.Markdown("## Training across hospitals without sharing X-rays")
            gr.Markdown(FL_INTRO)
            gr.HTML(FL_DIAGRAM)
            gr.Markdown("### Try it: how did the methods compare?")
            with gr.Row():
                fl_scen = gr.Dropdown(list(FL_SCENARIOS), value=list(FL_SCENARIOS)[0], label="Scenario")
                fl_metric = gr.Radio(list(FL_METRICS), value=list(FL_METRICS)[0], label="Show")
            fl_plot = gr.Plot(show_label=False)
            fl_cap = gr.Markdown()
            gr.Markdown("### What I found")
            gr.Markdown(FL_FINDINGS)
            for comp in (fl_scen, fl_metric):
                comp.change(lambda a, b: (fl_chart(a, b), fl_caption(a, b)), [fl_scen, fl_metric], [fl_plot, fl_cap])
            demo.load(lambda a, b: (fl_chart(a, b), fl_caption(a, b)), [fl_scen, fl_metric], [fl_plot, fl_cap])
        with gr.Tab("🏥 Hospitals"):
            gr.Markdown("**This tab is for hospitals and researchers, not for checking your own X-ray.** "
                        "It adapts the model to one hospital using a small labelled sample, in the spirit of federated "
                        "learning: in a real deployment this step would run inside the hospital, so its images would not "
                        "need to be shared. (In this online demo the images are uploaded to the app.) "
                        "Our external study found that about half of the accuracy lost on a new dataset came from shifted grade "
                        "boundaries, and that 25-50 labelled images recovered it. Upload a **.zip** of labelled radiographs from "
                        "your site: either folders named `0`-`4` (or `KL0`-`KL4`), or images plus a CSV with columns "
                        "`filename, grade`. At least 30 images; 50-200 recommended.")
            zin = gr.File(label="Labelled radiographs (.zip)", file_types=[".zip"])
            cbtn = gr.Button("Calibrate", variant="primary")
            cmsg = gr.Markdown()
            ctab = gr.Dataframe(label="Before and after (cross-validated on your images)", interactive=False)
            cbtn.click(calibrate, [zin], [cmsg, ctab, site_state, use_site], concurrency_limit=1)
        with gr.Tab("ℹ️ About"):
            gr.Markdown(about_md() + ABOUT_EXTRA)

def warm_up():
    """Load everything and run one dummy image, so the first real analysis is not slowed by start-up."""
    t0 = time.time()
    load_models(); _load_gate()
    dummy = Image.fromarray(np.full((224, 224), 128, np.uint8))
    try:
        ensemble_probs(prepare_xray(dummy))
        if _GATE.get("model") is not None:
            knee_check(dummy)
    except Exception as e:
        print("warm-up skipped:", e)
    print(f"warm-up done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    warm_up()
    demo.queue().launch(share=os.environ.get("KNEE_APP_SHARE") == "1")
