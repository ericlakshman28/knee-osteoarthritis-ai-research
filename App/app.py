"""
Knee Osteoarthritis KL Grading - research prototype (MSc project).

Model: the ORIGINAL ten-checkpoint ensemble (5 x ConvNeXt-Tiny + 5 x EfficientNetV2-S), with the
original preprocessing, decoder, temperature scaling, review threshold and APS conformal sets.
Added: Grad-CAM heatmaps, a plain-language reliability panel, an unfamiliar-image check,
site calibration from a small labelled sample, a downloadable PDF report and a model card.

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
                p = (m(batch).float().softmax(1) + m(torch.flip(batch, dims=[3])).float().softmax(1)) / 2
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
# Grad-CAM, averaged over the ten networks (last convolutional stage of each)
# ------------------------------------------------------------------------------------------------
def gradcam(x, target):
    x = x.to(DEVICE)
    cams = []
    for m in MODELS.values():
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
    fig, ax = plt.subplots(figsize=(5.2, 2.6))
    cols = ["#9aa7b8"] * 5
    for g in res["set_grades"]:
        cols[g] = "#5b8def"
    cols[res["main_grade"]] = "#1a56db"
    ax.bar(GRADES, res["raw"], color=cols)
    for i, v in enumerate(res["raw"]):
        ax.text(i, v + 0.015, f"{v:.0%}", ha="center", fontsize=9)
    ax.set_ylim(0, max(0.35, float(res["raw"].max()) + 0.12)); ax.set_ylabel("Probability")
    ax.spines[["top", "right"]].set_visible(False)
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
# Analyse tab
# ------------------------------------------------------------------------------------------------
def analyse(image, explain, use_site, site):
    if image is None:
        raise gr.Error("Please upload a knee X-ray image.")
    load_models()
    original = image if isinstance(image, Image.Image) else Image.open(image)
    gray = to_gray224(original)
    raw = ensemble_probs(prepare_xray(original))[0]
    res = reliability(raw, site if (use_site and site) else None)
    warn = image_checks(original, gray, res["entropy"])
    light = traffic_light(res, warn)
    target = res["main_grade"] if explain == "Predicted grade" else int(explain[-1])
    over = overlay(gray, gradcam(prepare_xray(original), target))

    md = [f"## Main grade: KL{res['main_grade']}" + (" *(site-calibrated)*" if res["site_calibrated"] else ""),
          f"{GRADE_TEXT[res['main_grade']]}",
          f"**Plausible range (90% prediction set):** {range_text(res['set_grades'])}",
          f"**Calibrated confidence:** {res['confidence']:.0%}  |  **Normalised entropy:** {res['entropy']:.2f} (0 = certain, 1 = uniform)"]
    if res["argmax_grade"] != res["main_grade"]:
        md.append(f"**Most probable single grade:** KL{res['argmax_grade']} (the main grade uses the original ordinal decoder).")
    if 1 in res["set_grades"] and res["main_grade"] != 1:
        note = f" (development KL1 recall {DEV_KL1_RECALL:.0%})" if DEV_KL1_RECALL is not None else ""
        md.append(f"**Early OA cannot be excluded:** KL1 is in the plausible range, and this decoder rarely outputs KL1{note}.")
    warn_md = ("### Image checks\n" + "\n".join(f"- {w}" for w in warn)) if warn else "### Image checks\nNo issues found."
    table = pd.DataFrame({"Grade": GRADES, "Ensemble probability": np.round(res["raw"], 4),
                          "Temperature-calibrated": np.round(res["calibrated"], 4),
                          "In prediction set": ["yes" if i in res["set_grades"] else "" for i in range(5)]})
    report = make_report(gray, over, res, warn, light)
    chart = prob_chart(res)
    return ("\n\n".join(md), light_html(*light), chart, over, warn_md, table, report)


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
on development data only. Heatmaps are Grad-CAM, averaged over the ten networks.

**Known limitations.**
- KL1 (doubtful early OA) is rarely output by the main decoder (development KL1 recall {kl1}). The project's decoder study showed that
  accuracy-tuned cut-points suppress KL1; the app therefore warns when KL1 is in the plausible range.
- In the project's external evaluation, the final research model's QWK fell from 0.86 to 0.67 on an independent dataset and prediction-set
  coverage fell from 96% to 71%. This original model was not tested externally. Use the image checks and site calibration.
- The research report's final model is a Swin Transformer seed ensemble; this app keeps the original model.
- Heatmaps show where the networks responded, not a clinical explanation.

**Not a medical device. Not for diagnosis or treatment.**
"""


CSS = ".gradio-container {max-width: 1180px !important}"

with gr.Blocks(title="Knee OA KL Grading - Research Prototype", css=CSS, theme=gr.themes.Soft()) as demo:
    site_state = gr.State(None)
    gr.Markdown("# Knee Osteoarthritis Severity Grading\n"
                "Explainable, uncertainty-aware KL grading with site calibration  ·  **MSc research prototype, not for clinical use**")
    with gr.Tabs():
        with gr.Tab("Analyse"):
            with gr.Row():
                with gr.Column(scale=5):
                    img = gr.Image(label="Knee radiograph (single knee)", type="pil", sources=["upload", "clipboard"], height=330)
                    with gr.Row():
                        explain = gr.Dropdown(["Predicted grade"] + GRADES, value="Predicted grade", label="Heatmap explains")
                        use_site = gr.Checkbox(label="Use site calibration", value=False, interactive=False)
                    btn = gr.Button("Analyse radiograph", variant="primary")
                    ex_dir = MODEL_DIR / "examples"
                    if ex_dir.exists() and any(ex_dir.iterdir()):
                        gr.Examples([str(p) for p in sorted(ex_dir.iterdir())], inputs=img)
                with gr.Column(scale=6):
                    light = gr.HTML()
                    summary = gr.Markdown()
                    heat = gr.Image(label="Grad-CAM heatmap (red = strongest response)", height=330, interactive=False)
            with gr.Row():
                probs = gr.Plot(label="Grade probabilities (dark blue = main grade, blue = in prediction set)")
                checks = gr.Markdown()
            table = gr.Dataframe(label="Details", interactive=False)
            report = gr.File(label="Download PDF report")
            btn.click(analyse, [img, explain, use_site, site_state], [summary, light, probs, heat, checks, table, report],
                      concurrency_limit=1)
        with gr.Tab("Calibrate for your site"):
            gr.Markdown("Our external study found that about half of the accuracy lost on a new dataset came from shifted grade "
                        "boundaries, and that 25-50 labelled images recovered it. Upload a **.zip** of labelled radiographs from "
                        "your site: either folders named `0`-`4` (or `KL0`-`KL4`), or images plus a CSV with columns "
                        "`filename, grade`. At least 30 images; 50-200 recommended.")
            zin = gr.File(label="Labelled radiographs (.zip)", file_types=[".zip"])
            cbtn = gr.Button("Calibrate", variant="primary")
            cmsg = gr.Markdown()
            ctab = gr.Dataframe(label="Before and after (cross-validated on your images)", interactive=False)
            cbtn.click(calibrate, [zin], [cmsg, ctab, site_state, use_site], concurrency_limit=1)
        with gr.Tab("About"):
            gr.Markdown(about_md())

if __name__ == "__main__":
    load_models()
    demo.queue().launch(share=os.environ.get("KNEE_APP_SHARE") == "1")
