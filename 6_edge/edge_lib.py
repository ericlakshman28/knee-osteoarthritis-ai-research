"""
edge_lib.py - run the knee-OA app ensemble on small devices (ONNX + INT8), and measure size, speed and accuracy.

Uses exactly the app's preprocessing (224x224 greyscale, ImageNet normalisation), the same 10 networks
(ConvNeXt-T and EfficientNetV2-S, 5 folds each), flip test-time augmentation and the app's cut-point decoder.
"""
import json, os, time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import cohen_kappa_score, confusion_matrix
from torchvision import transforms
from torchvision.models import convnext_tiny, efficientnet_v2_s

EVAL_TF = transforms.Compose([
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


# ------------------------------------------------------------------ preprocessing (identical to the app)
def to_gray224(image):
    if not isinstance(image, Image.Image):
        image = Image.open(image)
    image = image.convert("L")
    if image.size != (224, 224):
        image = image.resize((224, 224), Image.Resampling.BICUBIC)
    return np.asarray(image, dtype=np.uint8).copy()


def prepare(image):
    """-> float32 array (3, 224, 224)"""
    return EVAL_TF(Image.fromarray(to_gray224(image))).numpy()


def prepare_many(paths, every=200):
    out = np.empty((len(paths), 3, 224, 224), np.float32)
    for i, p in enumerate(paths):
        out[i] = prepare(p)
        if every and (i + 1) % every == 0:
            print(f"  prepared {i + 1}/{len(paths)}", flush=True)
    return out


# ------------------------------------------------------------------ models
def build_model(arch):
    if arch == "convnext_tiny":
        return convnext_tiny(weights=None, num_classes=5)
    if arch == "efficientnet_v2_s":
        return efficientnet_v2_s(weights=None, num_classes=5)
    raise ValueError(arch)


def load_recipe(models_dir):
    return json.loads((Path(models_dir) / "ensemble_recipe.json").read_text())


def load_torch_models(models_dir, members, folds=range(5)):
    models = {}
    for arch in members:
        for f in folds:
            m = build_model(arch)
            sd = torch.load(Path(models_dir) / arch / f"fold{f}.pt", map_location="cpu", weights_only=True)
            m.load_state_dict(sd, strict=True)
            models[(arch, f)] = m.eval()
    return models


@torch.no_grad()                                          # not inference_mode: keeps the model exportable afterwards
def torch_member_probs(model, X, batch=32, device="cpu"):
    """Flip-TTA softmax probabilities for one network. X: (n,3,224,224) float32 numpy."""
    model = model.to(device)
    out = []
    for i in range(0, len(X), batch):
        b = torch.from_numpy(X[i:i + batch]).to(device)
        both = model(torch.cat([b, torch.flip(b, dims=[3])])).float().softmax(1)
        out.append(((both[:len(b)] + both[len(b):]) / 2).cpu().numpy())
    model.to("cpu")
    return np.concatenate(out)


# ------------------------------------------------------------------ ONNX export and quantisation
def _exportable(model):
    """Parameters created in torch.inference_mode cannot be traced; replace them with normal copies."""
    with torch.no_grad():
        for t in list(model.parameters()) + list(model.buffers()):
            if t.is_inference():
                t.data = t.data.clone()
    return model


def export_onnx(model, path, opset=17):
    model = _exportable(model.eval().cpu())
    dummy = torch.randn(1, 3, 224, 224)
    kw = dict(input_names=["x"], output_names=["logits"], dynamic_axes={"x": {0: "n"}, "logits": {0: "n"}},
              opset_version=opset)
    try:
        torch.onnx.export(model, dummy, str(path), dynamo=False, **kw)
    except TypeError:                                     # older torch without the dynamo argument
        torch.onnx.export(model, dummy, str(path), **kw)
    return path


def quantize_dynamic_int8(src, dst):
    from onnxruntime.quantization import quantize_dynamic, QuantType
    quantize_dynamic(str(src), str(dst), weight_type=QuantType.QInt8)
    return dst


class _Calib:
    def __init__(self, X):
        self.it = iter([{"x": X[i:i + 1]} for i in range(len(X))])

    def get_next(self):
        return next(self.it, None)


def quantize_static_int8(src, dst, calib_X):
    """Weights and activations in 8-bit (QDQ format), calibrated on unlabelled development images."""
    from onnxruntime.quantization import quantize_static, QuantType, QuantFormat, CalibrationMethod
    from onnxruntime.quantization.shape_inference import quant_pre_process
    pre = Path(str(dst).replace(".onnx", "_pre.onnx"))
    try:
        quant_pre_process(str(src), str(pre), skip_symbolic_shape=True)
        source = pre
    except Exception as e:                                  # pre-processing is optional
        print("  (pre-processing skipped:", str(e).splitlines()[0][:80], ")")
        source = src
    quantize_static(str(source), str(dst), _Calib(calib_X), quant_format=QuantFormat.QDQ, per_channel=True,
                    activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
                    calibrate_method=CalibrationMethod.MinMax)
    if pre.exists():
        pre.unlink()
    return dst


def ort_session(path, threads=None):
    import onnxruntime as ort
    so = ort.SessionOptions()
    if threads:
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


def _softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def ort_member_probs(sess, X, batch=32):
    out = []
    for i in range(0, len(X), batch):
        b = X[i:i + batch]
        both = _softmax(sess.run(None, {"x": np.concatenate([b, b[:, :, :, ::-1]]).astype(np.float32)})[0])
        out.append((both[:len(b)] + both[len(b):]) / 2)
    return np.concatenate(out)


# ------------------------------------------------------------------ ensembles, metrics, statistics
def ensemble(member_probs, members, keys):
    """member_probs: {(arch, fold): (n,5)}. Mean over folds within each architecture, then over architectures."""
    per_arch = []
    for arch in members:
        ps = [member_probs[k] for k in keys if k[0] == arch]
        if ps:
            per_arch.append(np.mean(ps, 0))
    return np.mean(per_arch, 0)


def decode_cuts(P, cuts):
    return np.digitize(P @ np.arange(5), cuts).astype(int)


def metrics(y, pred):
    cm = confusion_matrix(y, pred, labels=range(5))
    return dict(qwk=float(cohen_kappa_score(y, pred, weights="quadratic")), accuracy=float((y == pred).mean()),
                kl1_recall=float(cm[1, 1] / max(1, cm[1].sum())))


def paired_patient_bootstrap(y, pred_a, pred_b, patients, reps=2000, seed=0):
    """CI for QWK(a) - QWK(b), resampling patients (both knees together)."""
    _, inv = np.unique(patients, return_inverse=True)
    groups = [np.flatnonzero(inv == g) for g in range(inv.max() + 1)]
    rng = np.random.default_rng(seed)
    q = lambda p, i: cohen_kappa_score(y[i], p[i], weights="quadratic")
    d = []
    for _ in range(reps):
        i = np.concatenate([groups[j] for j in rng.integers(0, len(groups), len(groups))])
        d.append(q(pred_a, i) - q(pred_b, i))
    full = np.arange(len(y))
    return q(pred_a, full) - q(pred_b, full), np.percentile(d, 2.5), np.percentile(d, 97.5)


# ------------------------------------------------------------------ speed and size
def size_mb(paths):
    return sum(os.path.getsize(p) for p in paths) / 1e6


def latency_ms(run_one, n=30, warmup=5):
    """Median milliseconds for run_one() (one X-ray through the whole configuration)."""
    for _ in range(warmup):
        run_one()
    ts = []
    for _ in range(n):
        t = time.perf_counter(); run_one(); ts.append((time.perf_counter() - t) * 1000)
    return float(np.median(ts))
