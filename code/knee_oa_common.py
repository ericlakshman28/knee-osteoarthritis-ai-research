"""
knee_oa_common.py — shared code for the Knee OA KL-grading project.

One module replaces the ~300 lines copied into every notebook. Anything that existing
cached results depend on (dataset parsing, DATA_SIG, fold manifest, training recipe,
prediction) is copied UNCHANGED from Notebook 01, so the saved folds, checkpoints and
out-of-fold predictions in `research_upgrade_v2` remain valid (DATA_SIG 97a5689fef9becbb).

New in this module (Track A+):
  * decoders + nested tuning for the decoder study (block 1C)
  * fast confusion-matrix metrics and patient-level PAIRED bootstrap (block 1H)
  * Holm correction and a non-inferiority helper (H3)
  * ordinal adaptive prediction sets, optional per-grade (Mondrian) calibration (block 1G)
  * grade-balanced loss + bounded reliability weights for RA-FL (block 1D)
  * patient-safe client partitions: Dirichlet (unchanged) and real sites, plus local validation splits

Usage in a notebook:
    import sys; sys.path.insert(0, '/content/drive/MyDrive/Knee_OA_Final_Project/code')
    import knee_oa_common as K
    cfg = K.Config()
    data = K.load_kaggle_dataset(K.download_kaggle_root())
    assert data.data_sig == K.EXPECTED_DATA_SIG
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import re
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path

import numpy as np
import pandas as pd

N_CLASSES = 5
EV = np.arange(N_CLASSES)
EXPECTED_DATA_SIG = '97a5689fef9becbb'
KAGGLE_DATASET = 'shashwatwork/knee-osteoarthritis-dataset-with-severity'


# =====================================================================================
# Configuration (core values identical to the original notebooks' CFG_CORE)
# =====================================================================================
@dataclass
class Config:
    SEED: int = 42
    PREPROCESS: str = 'none'
    CV_FOLDS: int = 5
    EPOCHS: int = 25
    BATCH: int = 32
    WEIGHT_POWER: float = 0.5
    LABEL_SMOOTH: float = 0.05
    WD: float = 0.05
    NUM_WORKERS: int = 2
    LR_TABLE: dict = field(default_factory=lambda: {
        'convnext_tiny': 1e-4, 'efficientnet_v2_s': 2e-4, 'swin_t': 5e-5,
        'densenet121': 2e-4, 'vit_b_16': 5e-5})
    # federated learning (as Notebook 05)
    FL_BATCH: int = 16
    FL_SGD_LR: float = 5e-3
    FL_MOMENTUM: float = 0.9
    FL_MU: float = 0.01
    FL_LOCAL_EPOCHS: int = 1

    def core(self) -> dict:
        """The settings that cached results depend on (same keys as the old CFG_CORE)."""
        return dict(SEED=self.SEED, PREPROCESS=self.PREPROCESS, CV_FOLDS=self.CV_FOLDS, EPOCHS=self.EPOCHS,
                    BATCH=self.BATCH, WEIGHT_POWER=self.WEIGHT_POWER, LABEL_SMOOTH=self.LABEL_SMOOTH, WD=self.WD)


def check_config(cfg: Config, out: Path) -> None:
    """Refuse to mix results produced with different core settings (same rule as before)."""
    path = Path(out) / 'config_core.json'
    core = cfg.core()
    if path.exists():
        saved = json.loads(path.read_text())
        diff = {k: (saved.get(k), core[k]) for k in core if saved.get(k) != core[k]}
        assert not diff, f'Core settings differ from cached results (saved, now): {diff}'
    else:
        path.write_text(json.dumps(core, indent=2))


def seed_all(seed: int, deterministic: bool = False) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def file_sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


# =====================================================================================
# Data (parsing and DATA_SIG identical to Notebook 01)
# =====================================================================================
@dataclass
class KneeData:
    frame: pd.DataFrame
    images: dict
    data_sig: str

    @property
    def train(self):
        return self.frame[self.frame.split == 'train'].reset_index(drop=True)

    @property
    def val(self):
        return self.frame[self.frame.split == 'val'].reset_index(drop=True)

    @property
    def test(self):
        return self.frame[self.frame.split == 'test'].reset_index(drop=True)

    @property
    def dev(self):
        """train + val, in the order Notebook 01 used to build folds.csv."""
        return pd.concat([self.train, self.val]).reset_index(drop=True)


def download_kaggle_root() -> Path:
    import kagglehub
    return Path(kagglehub.dataset_download(KAGGLE_DATASET))


def load_kaggle_dataset(root, preprocess: str = 'none') -> KneeData:
    """Read every image once (224x224 grayscale). Runs the same audits as Notebook 01."""
    from PIL import Image
    root = Path(root)
    rows, images = [], {}
    for split in ['train', 'val', 'test']:
        for g in range(N_CLASSES):
            for p in sorted((root / split / str(g)).glob('*.png')):
                m = re.fullmatch(r'(\d+)([LR]|_[12])', p.stem)
                assert m, f'Unexpected filename (cannot read patient ID): {p.name}'
                with Image.open(p) as im:
                    im = im.convert('L')
                    if im.size != (224, 224):
                        im = im.resize((224, 224), Image.BICUBIC)
                    arr = np.asarray(im, dtype=np.uint8).copy()
                rel = str(p.relative_to(root))
                images[rel] = arr
                rows.append(dict(rel=rel, split=split, grade=g, patient=m.group(1),
                                 phash=hashlib.sha256(arr.tobytes()).hexdigest()))
    frame = pd.DataFrame(rows)
    assert not frame.empty, 'No images found: check dataset layout.'
    assert (frame.groupby('patient').split.nunique() == 1).all(), 'Patient leakage across splits!'
    assert (frame.groupby('phash').split.nunique() == 1).all(), 'Identical image in several splits!'
    assert (frame.groupby('phash').grade.nunique() == 1).all(), 'Identical images with conflicting grades!'
    frame = frame.drop_duplicates('phash').reset_index(drop=True)
    sig = hashlib.sha256(frame[['rel', 'grade', 'split']].to_csv(index=False).encode()).hexdigest()[:16]
    if preprocess != 'none':
        sig += '_' + preprocess
        images = {r: apply_pp(images[r], preprocess) for r in frame.rel}
    return KneeData(frame, images, sig)


def load_folds(out, dev: pd.DataFrame, cv_folds: int = 5, test: pd.DataFrame | None = None) -> pd.DataFrame:
    """Attach the SHARED patient-disjoint fold manifest (folds.csv). Never creates a new one."""
    manifest = Path(out) / 'folds.csv'
    assert manifest.exists(), f'{manifest} missing: the fold manifest is created only by Notebook 01.'
    saved = pd.read_csv(manifest, dtype={'rel': str, 'patient': str, 'grade': int, 'fold': int})
    assert not saved.rel.duplicated().any(), 'Duplicate image paths in fold manifest'
    exp = dev[['rel', 'patient', 'grade']].astype({'rel': str, 'patient': str})
    merged = exp.merge(saved, on=['rel', 'patient', 'grade'], how='left', validate='one_to_one')
    assert len(saved) == len(exp) and merged.fold.notna().all(), 'Saved folds do not match this dataset.'
    dev = dev.copy()
    dev['fold'] = merged.fold.astype(int).values
    assert set(dev.fold.unique()) == set(range(cv_folds))
    for k in range(cv_folds):
        assert not (set(dev.loc[dev.fold != k, 'patient']) & set(dev.loc[dev.fold == k, 'patient'])), 'Fold leakage'
    if test is not None:
        assert not (set(dev.patient) & set(test.patient)), 'Development/test patient leakage'
    return dev


# ---- optional preprocessing (unchanged; the ablation found none of it helps) ----
def pp_clahe(a, clip=2.0, tile=8):
    import cv2
    return cv2.createCLAHE(clipLimit=clip, tileGridSize=(tile, tile)).apply(a)


def pp_denoise(a, h=5):
    import cv2
    return cv2.fastNlMeansDenoising(a, None, h, 7, 21)


def pp_enhance(a, amount=0.7, sigma=2.0):
    import cv2
    blur = cv2.GaussianBlur(a, (0, 0), sigma)
    return cv2.addWeighted(a, 1 + amount, blur, -amount, 0)


def pp_roi(a, frac=0.8):
    import cv2
    h, w = a.shape
    sm = cv2.GaussianBlur(a, (0, 0), 3)
    thr, _ = cv2.threshold(sm, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    m = (sm > thr).astype(np.float32)
    if m.sum() < 50:
        cy, cx = h / 2, w / 2
    else:
        ys, xs = np.indices(m.shape)
        cy, cx = (ys * m).sum() / m.sum(), (xs * m).sum() / m.sum()
    s = int(round(frac * min(h, w)))
    y0 = int(np.clip(round(cy - s / 2), 0, h - s))
    x0 = int(np.clip(round(cx - s / 2), 0, w - s))
    return cv2.resize(a[y0:y0 + s, x0:x0 + s], (w, h), interpolation=cv2.INTER_CUBIC)


PP = {'none': [], 'clahe': [pp_clahe], 'denoise': [pp_denoise], 'enhance': [pp_enhance], 'roi': [pp_roi],
      'full': [pp_roi, pp_denoise, pp_clahe]}


def apply_pp(a, name):
    for f in PP[name]:
        a = f(a)
    return a


# =====================================================================================
# Models, loaders, training, prediction (recipe identical to Notebook 01)
# =====================================================================================
def _tv():
    import torch
    from torch import nn
    from torch.utils.data import Dataset, DataLoader
    from torchvision import transforms
    return torch, nn, Dataset, DataLoader, transforms


def device():
    import torch
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def transforms_pair():
    _, _, _, _, T = _tv()
    norm = T.Normalize([.485, .456, .406], [.229, .224, .225])
    eval_tf = T.Compose([T.Grayscale(3), T.ToTensor(), norm])
    train_tf = T.Compose([
        T.Grayscale(3), T.RandomHorizontalFlip(), T.RandomRotation(5),
        T.RandomAffine(0, translate=(.03, .03), scale=(.95, 1.05)),
        T.ColorJitter(brightness=.1, contrast=.1), T.ToTensor(), norm])
    return train_tf, eval_tf


def make_loader(frame, images, train=False, batch=32, tf=None, num_workers=2):
    torch, _, Dataset, DataLoader, _ = _tv()
    from PIL import Image
    train_tf, eval_tf = transforms_pair()

    class KneeDS(Dataset):
        def __init__(self, fr, t):
            self.rel, self.y, self.t = fr.rel.tolist(), fr.grade.astype(int).tolist(), t

        def __len__(self):
            return len(self.rel)

        def __getitem__(self, i):
            return self.t(Image.fromarray(images[self.rel[i]])), self.y[i]

    ds = KneeDS(frame, tf or (train_tf if train else eval_tf))
    return DataLoader(ds, batch_size=batch, shuffle=train, drop_last=bool(train and len(ds) > batch),
                      num_workers=num_workers, pin_memory=device().type == 'cuda')


def build_model(arch, pretrained=True):
    _, nn, _, _, _ = _tv()
    from torchvision import models as M
    if arch == 'convnext_tiny':
        m = M.convnext_tiny(weights=M.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None)
        m.classifier[2] = nn.Linear(m.classifier[2].in_features, N_CLASSES)
    elif arch == 'efficientnet_v2_s':
        m = M.efficientnet_v2_s(weights=M.EfficientNet_V2_S_Weights.DEFAULT if pretrained else None)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, N_CLASSES)
    elif arch == 'swin_t':
        m = M.swin_t(weights=M.Swin_T_Weights.DEFAULT if pretrained else None)
        m.head = nn.Linear(m.head.in_features, N_CLASSES)
    elif arch == 'densenet121':
        m = M.densenet121(weights=M.DenseNet121_Weights.DEFAULT if pretrained else None)
        m.classifier = nn.Linear(m.classifier.in_features, N_CLASSES)
    elif arch == 'vit_b_16':
        m = M.vit_b_16(weights=M.ViT_B_16_Weights.DEFAULT if pretrained else None)
        m.heads.head = nn.Linear(m.heads.head.in_features, N_CLASSES)
    else:
        raise ValueError(arch)
    return m


def head_of(m, arch):
    return {'convnext_tiny': lambda: m.classifier[2], 'efficientnet_v2_s': lambda: m.classifier[1],
            'swin_t': lambda: m.head, 'densenet121': lambda: m.classifier,
            'vit_b_16': lambda: m.heads.head}[arch]()


def class_weights(frame, power):
    import torch
    c = np.bincount(frame.grade, minlength=N_CLASSES)
    w = (len(frame) / (N_CLASSES * np.maximum(c, 1))) ** power
    return torch.tensor(w / w.mean(), dtype=torch.float32)


def lr_scale(step, warm, total):
    if step < warm:
        return (step + 1) / warm
    return 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))


def train_model(arch, lr, train_frame, images, cfg: Config, seed, tag, pretrained=True, augment=True,
                deterministic=False, log=print):
    """Fixed cosine schedule with warm-up; returns FINAL-epoch weights (no selection on evaluation data).
    Identical to Notebook 01 except that `deterministic=True` additionally fixes cuDNN algorithms."""
    torch, nn, _, _, _ = _tv()
    dev = device()
    seed_all(seed, deterministic)
    model = build_model(arch, pretrained).to(dev)
    head_ids = {id(p) for p in head_of(model, arch).parameters()}
    opt = torch.optim.AdamW([
        dict(params=[p for p in model.parameters() if id(p) not in head_ids], lr=lr, base_lr=lr),
        dict(params=list(head_of(model, arch).parameters()), lr=lr * 5, base_lr=lr * 5)], weight_decay=cfg.WD)
    crit = nn.CrossEntropyLoss(weight=class_weights(train_frame, cfg.WEIGHT_POWER).to(dev),
                               label_smoothing=cfg.LABEL_SMOOTH)
    scaler = torch.amp.GradScaler('cuda', enabled=dev.type == 'cuda')
    _, eval_tf = transforms_pair()
    loader = make_loader(train_frame, images, True, cfg.BATCH, tf=None if augment else eval_tf,
                         num_workers=cfg.NUM_WORKERS)
    spe = len(loader)
    total = cfg.EPOCHS * spe
    warm = max(1, min(2 * spe, total // 5))
    step = 0
    for ep in range(cfg.EPOCHS):
        seed_all(seed + ep, deterministic)
        model.train()
        t0, run = time.time(), 0.0
        for x, y in loader:
            f = lr_scale(step, warm, total)
            for g in opt.param_groups:
                g['lr'] = g['base_lr'] * f
            x, y = x.to(dev), y.to(dev)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=dev.type, enabled=dev.type == 'cuda'):
                loss = crit(model(x), y)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            run += loss.item()
            step += 1
        if log:
            log(f'[{tag}] epoch {ep + 1:02d}/{cfg.EPOCHS} | loss {run / spe:.4f} | {time.time() - t0:.0f}s')
    return model


def predict_probs(model, frame, images, flip=True, batch=64, num_workers=2):
    torch, _, _, _, _ = _tv()
    dev = device()
    model.eval().to(dev)
    out = []
    with torch.inference_mode():
        for x, _ in make_loader(frame, images, False, batch, num_workers=num_workers):
            x = x.to(dev)
            with torch.autocast(device_type=dev.type, enabled=dev.type == 'cuda'):
                p = model(x).float().softmax(1)
                if flip:
                    p = (p + model(torch.flip(x, dims=[3])).float().softmax(1)) / 2
            out.append(p.cpu().numpy())
    return np.concatenate(out)


def save_checkpoint(model, path, meta: dict) -> None:
    """Weights + a JSON sidecar with everything needed to interpret them."""
    import torch
    path = Path(path)
    torch.save({n: v.detach().cpu() for n, v in model.state_dict().items()}, path)
    meta = dict(meta, saved_at=time.strftime('%Y-%m-%dT%H:%M:%S'), classes=[f'KL{g}' for g in range(N_CLASSES)],
                normalisation='ImageNet mean/std on 3x replicated grayscale, 224x224')
    path.with_suffix('.json').write_text(json.dumps(meta, indent=2, default=str))


# =====================================================================================
# Metrics — fast, confusion-matrix based (identical values to sklearn)
# =====================================================================================
def confusion(y, pred, k=N_CLASSES):
    y, pred = np.asarray(y, int), np.asarray(pred, int)
    return np.bincount(y * k + pred, minlength=k * k).reshape(k, k).astype(float)


def metrics_from_cm(cm) -> dict:
    cm = np.asarray(cm, float)
    k = cm.shape[0]
    n = cm.sum()
    idx = np.arange(k)
    tp = np.diag(cm)
    row, col = cm.sum(1), cm.sum(0)
    recall = np.divide(tp, row, out=np.zeros(k), where=row > 0)
    precision = np.divide(tp, col, out=np.zeros(k), where=col > 0)
    f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros(k), where=(precision + recall) > 0)
    W = (idx[:, None] - idx[None, :]) ** 2 / (k - 1) ** 2
    E = np.outer(row, col) / max(n, 1)
    den = (W * E).sum()
    qwk = 1 - (W * cm).sum() / den if den > 0 else 0.0
    dist = np.abs(idx[:, None] - idx[None, :])
    out = dict(n=int(n), accuracy=tp.sum() / n, balanced_accuracy=recall[row > 0].mean(), macro_f1=f1.mean(),
               qwk=qwk, mae=(dist * cm).sum() / n, within_1=cm[dist <= 1].sum() / n)
    for g in range(k):
        out[f'KL{g}_recall'] = recall[g]
        out[f'KL{g}_precision'] = precision[g]
    return {a: float(b) if not isinstance(b, int) else b for a, b in out.items()}


def metrics(y, pred) -> dict:
    return metrics_from_cm(confusion(y, pred))


def qwk(y, pred) -> float:
    return metrics_from_cm(confusion(y, pred))['qwk']


def ece_score(conf, correct, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    e, table = 0.0, []
    for i in range(bins):
        m = (conf >= edges[i]) & ((conf < edges[i + 1]) if i < bins - 1 else (conf <= edges[i + 1]))
        if m.sum() == 0:
            continue
        e += m.mean() * abs(correct[m].mean() - conf[m].mean())
        table.append(dict(lo=edges[i], hi=edges[i + 1], n=int(m.sum()), acc=float(correct[m].mean()),
                          conf=float(conf[m].mean())))
    return float(e), pd.DataFrame(table)


def brier(P, y):
    return float(np.mean(np.sum((P - np.eye(N_CLASSES)[y]) ** 2, axis=1)))


def norm_entropy(P):
    return -(P * np.log(P + 1e-12)).sum(1) / np.log(N_CLASSES)


def temper(P, T):
    z = np.log(P + 1e-12) / T
    z -= z.max(1, keepdims=True)
    q = np.exp(z)
    return q / q.sum(1, keepdims=True)


def fit_temperature(P, y):
    ts = np.linspace(.5, 3, 126)
    nll = [-np.mean(np.log(temper(P, t)[np.arange(len(y)), y] + 1e-12)) for t in ts]
    return float(ts[int(np.argmin(nll))])


# =====================================================================================
# Decoders (block 1C): probability matrix -> KL grade
# =====================================================================================
def decode_cuts(P, cuts):
    return np.digitize(P @ EV, cuts)


def tune_cuts(P, y, criterion='accuracy', passes=3, grid=61):
    """Coordinate search for 4 boundaries on the expected grade.
    criterion='accuracy' reproduces Notebook 02 exactly; 'qwk' optimises quadratic kappa."""
    cuts = np.array([.5, 1.5, 2.5, 3.5])
    ev = P @ EV
    y = np.asarray(y, int)
    score = (lambda pred: (pred == y).mean()) if criterion == 'accuracy' else (lambda pred: qwk(y, pred))
    for _ in range(passes):
        for i in range(4):
            lo = cuts[i - 1] + .05 if i > 0 else -.5
            hi = cuts[i + 1] - .05 if i < 3 else 4.5
            best, best_c = -np.inf, cuts[i]
            for c in np.linspace(lo, hi, grid):
                t = cuts.copy()
                t[i] = c
                s = score(np.digitize(ev, t))
                if s > best:
                    best, best_c = s, c
            cuts[i] = best_c
    return cuts


def prior_adjusted(P, prior, tau):
    """Logit adjustment: argmax of log p - tau * log prior (tau=0 is plain argmax)."""
    return np.argmax(np.log(P + 1e-12) - tau * np.log(np.asarray(prior) + 1e-12), axis=1)


TAU_GRID = np.round(np.arange(0, 1.51, 0.1), 2)


def fit_decoder(name, P, y):
    """Fit a decoder's parameters on (P, y). Returns a dict of parameters (empty if none)."""
    y = np.asarray(y, int)
    if name in ('argmax', 'ev_round'):
        return {}
    if name == 'cuts_accuracy':
        return dict(cuts=tune_cuts(P, y, 'accuracy'))
    if name == 'cuts_qwk':
        return dict(cuts=tune_cuts(P, y, 'qwk'))
    if name == 'prior_adjusted':
        prior = np.bincount(y, minlength=N_CLASSES) / len(y)
        best = max(TAU_GRID, key=lambda t: qwk(y, prior_adjusted(P, prior, t)))
        return dict(prior=prior, tau=float(best))
    raise ValueError(name)


def apply_decoder(name, P, params):
    if name == 'argmax':
        return P.argmax(1)
    if name == 'ev_round':
        return np.clip(np.rint(P @ EV), 0, N_CLASSES - 1).astype(int)
    if name in ('cuts_accuracy', 'cuts_qwk'):
        return decode_cuts(P, params['cuts'])
    if name == 'prior_adjusted':
        return prior_adjusted(P, params['prior'], params['tau'])
    raise ValueError(name)


DECODERS = ['argmax', 'cuts_accuracy', 'cuts_qwk', 'ev_round', 'prior_adjusted']


def nested_decode(name, P, y, folds):
    """Honest out-of-fold decoding: parameters fitted on the other folds, applied to the held-out fold."""
    y, folds = np.asarray(y, int), np.asarray(folds)
    pred = np.empty(len(y), dtype=int)
    params = {}
    for k in np.unique(folds):
        m = folds == k
        prm = fit_decoder(name, P[~m], y[~m])
        pred[m] = apply_decoder(name, P[m], prm)
        params[int(k)] = prm
    return pred, params


# =====================================================================================
# Statistics (block 1H)
# =====================================================================================
def _patient_cms(y, preds, patients):
    """Per-patient confusion matrices for one or more prediction vectors: shape (n_pred, n_pat, 5, 5)."""
    y = np.asarray(y, int)
    _, pid = np.unique(np.asarray(patients).astype(str), return_inverse=True)
    n_pat = pid.max() + 1
    out = []
    for p in preds:
        code = pid * 25 + y * 5 + np.asarray(p, int)
        out.append(np.bincount(code, minlength=n_pat * 25).reshape(n_pat, 5, 5))
    return np.stack(out).astype(float), n_pat


def patient_bootstrap(y, pred, patients, metric='qwk', n_boot=2000, seed=42):
    """95% CI for one metric, resampling PATIENTS (both knees move together)."""
    cms, n_pat = _patient_cms(y, [pred], patients)
    rng = np.random.default_rng(seed)
    counts = rng.multinomial(n_pat, np.full(n_pat, 1 / n_pat), size=n_boot)
    vals = np.array([metrics_from_cm(np.tensordot(c, cms[0], axes=1))[metric] for c in counts])
    point = metrics(y, pred)[metric]
    lo, hi = np.quantile(vals, [.025, .975])
    return dict(metric=metric, estimate=point, ci_low=float(lo), ci_high=float(hi))


def paired_bootstrap(y, pred_a, pred_b, patients, metric='qwk', n_boot=2000, seed=42):
    """Difference B - A on the same images, patient-level paired bootstrap.
    Returns the estimate, a 95% percentile CI and a two-sided bootstrap p-value."""
    cms, n_pat = _patient_cms(y, [pred_a, pred_b], patients)
    rng = np.random.default_rng(seed)
    counts = rng.multinomial(n_pat, np.full(n_pat, 1 / n_pat), size=n_boot)
    diffs = np.empty(n_boot)
    for i, c in enumerate(counts):
        diffs[i] = (metrics_from_cm(np.tensordot(c, cms[1], axes=1))[metric]
                    - metrics_from_cm(np.tensordot(c, cms[0], axes=1))[metric])
    est = metrics(y, pred_b)[metric] - metrics(y, pred_a)[metric]
    lo, hi = np.quantile(diffs, [.025, .975])
    p = 2 * min((diffs <= 0).mean(), (diffs >= 0).mean())
    return dict(metric=metric, diff=float(est), ci_low=float(lo), ci_high=float(hi), p_boot=float(min(1.0, p)),
                boot_diffs=diffs)


def non_inferior(diff_ci_low, margin):
    """H3: B is non-inferior to A if the lower 95% bound of (B - A) is above -margin."""
    return bool(diff_ci_low > -abs(margin))


def holm(pvals):
    """Holm–Bonferroni adjusted p-values (same order as input)."""
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def mean_sd(values):
    v = np.asarray(values, float)
    return f'{v.mean():.3f} ± {v.std(ddof=1) if len(v) > 1 else 0:.3f}'


# =====================================================================================
# Ordinal conformal prediction (block 1G) — contiguous grade ranges
# =====================================================================================
def ordinal_aps_scores(P):
    """For every image and every grade y: the probability mass of the contiguous set grown
    greedily from the mode (adding the more probable neighbour each step) at the moment y joins.
    Lower = more conforming. Shape (n, 5). Follows the Ordinal APS idea (Lu et al. 2022)."""
    P = np.asarray(P, float)
    n, k = P.shape
    S = np.empty((n, k))
    for i in range(n):
        p = P[i]
        lo = hi = int(p.argmax())
        mass = p[lo]
        S[i, lo] = mass
        while lo > 0 or hi < k - 1:
            left = p[lo - 1] if lo > 0 else -1.0
            right = p[hi + 1] if hi < k - 1 else -1.0
            if left >= right:
                lo -= 1
                mass += p[lo]
                S[i, lo] = mass
            else:
                hi += 1
                mass += p[hi]
                S[i, hi] = mass
    return S


def conformal_quantile(scores, alpha):
    s = np.sort(np.asarray(scores, float))
    n = len(s)
    r = int(np.ceil((n + 1) * (1 - alpha)))
    return float(s[r - 1]) if r <= n else float('inf')


def fit_ordinal_conformal(P_cal, y_cal, alpha=0.1, mondrian=False):
    """Returns qhat (float) or, with mondrian=True, one qhat per true grade."""
    sc = ordinal_aps_scores(P_cal)[np.arange(len(y_cal)), np.asarray(y_cal, int)]
    if not mondrian:
        return conformal_quantile(sc, alpha)
    y_cal = np.asarray(y_cal, int)
    return {g: conformal_quantile(sc[y_cal == g], alpha) for g in range(N_CLASSES)}


def ordinal_sets(P, qhat):
    """Boolean (n, 5) membership; every row is a contiguous range containing the argmax.
    With per-grade qhat (Mondrian) a grade joins if its own threshold admits it; the result
    is closed to the smallest contiguous range covering the admitted grades and the mode."""
    S = ordinal_aps_scores(P)
    if isinstance(qhat, dict):
        q = np.array([qhat[g] for g in range(N_CLASSES)])[None, :]
    else:
        q = qhat
    inc = S <= q + 1e-12
    inc[np.arange(len(P)), P.argmax(1)] = True
    idx = np.arange(N_CLASSES)[None, :]
    lo = np.where(inc, idx, N_CLASSES).min(1)[:, None]
    hi = np.where(inc, idx, -1).max(1)[:, None]
    return (idx >= lo) & (idx <= hi)


def set_report(sets, y):
    y = np.asarray(y, int)
    hit = sets[np.arange(len(y)), y]
    size = sets.sum(1)
    rows = [dict(grade='all', n=len(y), coverage=hit.mean(), mean_size=size.mean(), singleton=(size == 1).mean())]
    for g in range(N_CLASSES):
        m = y == g
        if m.any():
            rows.append(dict(grade=f'KL{g}', n=int(m.sum()), coverage=hit[m].mean(), mean_size=size[m].mean(),
                             singleton=(size[m] == 1).mean()))
    return pd.DataFrame(rows)


def readable_sets(sets):
    out = []
    for row in sets:
        g = np.where(row)[0]
        out.append(f'KL{g[0]}' if len(g) == 1 else f'KL{g[0]}–KL{g[-1]}')
    return out


# =====================================================================================
# Federated learning helpers (block 1D)
# =====================================================================================
def make_clients_dirichlet(frame, n, alpha, seed, min_size=16, tries=50):
    """Unchanged from Notebook 05 (patient-safe Dirichlet split), including the retry rule."""
    def once(s):
        rng = np.random.default_rng(s)
        subj = frame.groupby('patient').grade.max().reset_index()
        assign = {}
        for g in sorted(subj.grade.unique()):
            ids = subj.loc[subj.grade == g, 'patient'].to_numpy().copy()
            rng.shuffle(ids)
            props = rng.dirichlet(np.repeat(alpha, n))
            cuts = (np.cumsum(props)[:-1] * len(ids)).astype(int)
            for c, grp in enumerate(np.split(ids, cuts)):
                for pid in grp:
                    assign[pid] = f'Hospital_{chr(65 + c)}'
        part = frame.assign(client=frame.patient.map(assign))
        return {nm: part[part.client == nm].reset_index(drop=True) for nm in [f'Hospital_{chr(65 + c)}' for c in range(n)]}
    for t in range(tries):
        cl = once(seed + t)
        if all(len(c) >= min_size for c in cl.values()):
            return cl
    cl = {k: v for k, v in once(seed).items() if len(v) >= min_size}
    assert len(cl) >= 2, 'Too few usable clients.'
    return cl


def make_clients_by_site(frame, site_of_patient: dict, prefix='Site_'):
    """Real-site partition: each patient goes to the client of their recruitment site."""
    f = frame.assign(client=frame.patient.astype(str).map({str(k): f'{prefix}{v}' for k, v in site_of_patient.items()}))
    missing = f.client.isna().sum()
    assert missing == 0, f'{missing} images have no site: check the linkage.'
    assert (f.groupby('patient').client.nunique() == 1).all()
    return {nm: g.reset_index(drop=True) for nm, g in f.groupby('client')}


def local_validation_split(client_frame, frac=0.15, seed=42):
    """Patient-grouped, grade-stratified local validation split inside ONE client."""
    from sklearn.model_selection import StratifiedGroupKFold
    n_splits = max(2, int(round(1 / frac)))
    y = client_frame.grade.values   # a grade rarer than n_splits only triggers a sklearn warning
    sgk = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    tr_idx, va_idx = next(sgk.split(client_frame, y, client_frame.patient.values))
    tr, va = client_frame.iloc[tr_idx].reset_index(drop=True), client_frame.iloc[va_idx].reset_index(drop=True)
    assert not (set(tr.patient) & set(va.patient))
    return tr, va


def adjacent_label_noise(frame, p, seed):
    """Unchanged from Notebook 05: +-1 grade noise on a fraction p of images."""
    r = np.random.default_rng(seed)
    f = frame.copy()
    flip = r.random(len(f)) < p
    g = f.grade.values.copy()
    g[flip] = np.clip(g[flip] + r.choice([-1, 1], len(f))[flip], 0, N_CLASSES - 1)
    f['grade'] = g
    return f


def grade_balanced_nll(P, y):
    """Mean over grades PRESENT of the mean negative log-likelihood within that grade.
    A client cannot look reliable just because most of its images are easy KL0 cases."""
    P, y = np.asarray(P, float), np.asarray(y, int)
    nll = -np.log(np.clip(P[np.arange(len(y)), y], 1e-12, 1))
    per = [nll[y == g].mean() for g in range(N_CLASSES) if (y == g).any()]
    return float(np.mean(per))


def ra_weights(sizes, scores, beta=0.5, min_ratio=0.5, max_ratio=2.0):
    """Notebook 10's bounded reliability weighting, generalised: `scores` are LOSSES (lower = more reliable).
    beta=0 reduces exactly to size-weighted FedAvg."""
    ns, ls = np.asarray(sizes, float), np.asarray(scores, float)
    assert len(ns) == len(ls) and len(ns) > 0 and np.all(ns > 0) and np.all(np.isfinite(ls))
    base = ns / ns.sum()
    if beta == 0:
        return base
    score = np.exp(np.clip(-beta * (ls - np.average(ls, weights=base)), -20, 20))
    w = base * np.clip(score, min_ratio, max_ratio)
    return w / w.sum()


# =====================================================================================
# Result loading helpers
# =====================================================================================
def load_oof(out, arch, n_dev, data_sig, seed_tag='', folds=5):
    """Assemble out-of-fold probabilities for one architecture (and seed tag, '' = original seed 42 run)."""
    d = Path(out) / 'cv' / (arch + seed_tag)
    P = np.full((n_dev, N_CLASSES), np.nan)
    for k in range(folds):
        with np.load(d / f'fold{k}.npz') as z:
            assert str(z['data_sig']) == data_sig, f'{d}/fold{k}.npz: data signature mismatch'
            P[z['oof_index']] = z['oof_probs']
    assert np.isfinite(P).all(), f'{d}: incomplete OOF coverage'
    return P


# =====================================================================================
# Federated engine (block 1D). Local training and FedAvg/FedProx/FedNova maths copied from
# Notebook 05; RA-FL weighting from Notebook 10, generalised to the grade-balanced score.
# Round selection uses global-validation QWK (pre-registered), not accuracy.
# =====================================================================================
FL_METHODS = ['fedavg', 'fedprox', 'fednova', 'ra_loss', 'ra_bal']


def fl_criterion(train_frame, cfg: Config):
    _, nn, _, _, _ = _tv()
    return nn.CrossEntropyLoss(weight=class_weights(train_frame, cfg.WEIGHT_POWER).to(device()),
                               label_smoothing=cfg.LABEL_SMOOTH)


def fl_local_train(model, loader, method, g_state, cfg: Config, crit):
    """Unchanged from Notebook 05: SGD for every method; FedProx adds the proximal term."""
    torch, nn, _, _, _ = _tv()
    dev = device()
    model.train()
    opt = torch.optim.SGD(model.parameters(), lr=cfg.FL_SGD_LR, momentum=cfg.FL_MOMENTUM)
    scaler = torch.amp.GradScaler('cuda', enabled=dev.type == 'cuda')
    gp = [g_state[n].to(dev) for n, _ in model.named_parameters()] if method == 'fedprox' else None
    steps, tot, n = 0, 0.0, 0
    for _ in range(cfg.FL_LOCAL_EPOCHS):
        for x, y in loader:
            x, y = x.to(dev), y.to(dev)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=dev.type, enabled=dev.type == 'cuda'):
                loss = crit(model(x), y)
            if method == 'fedprox':
                loss = loss + cfg.FL_MU / 2 * sum(((p - g) ** 2).sum() for p, g in zip(model.parameters(), gp))
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            tot += loss.item() * len(y)
            n += len(y)
            steps += 1
    return tot / max(n, 1), steps


def fl_aggregate(method, g_state, states, sizes, steps, param_names, momentum=0.9, weights=None):
    """FedNova exactly as Notebook 05; every other method = weighted average of client updates
    (weights default to sample-size fractions, i.e. FedAvg)."""
    import torch
    N = float(sum(sizes))
    p = [s / N for s in sizes] if weights is None else [float(w) for w in weights]
    assert abs(sum(p) - 1) < 1e-6
    new = {}
    if method == 'fednova':
        rho = momentum
        a = [(t - rho * (1 - rho ** t) / (1 - rho)) / (1 - rho) for t in steps]
        ps = [s / N for s in sizes]
        tau_eff = sum(pi * ai for pi, ai in zip(ps, a))
    for k, gv in g_state.items():
        if not torch.is_floating_point(gv):
            new[k] = gv.clone()
            continue
        if method == 'fednova' and k in param_names:
            d = sum(pi * (gv - s[k]) / ai for pi, ai, s in zip(ps, a, states))
            new[k] = gv - tau_eff * d
        else:
            new[k] = gv + sum(pi * (s[k] - gv) for pi, s in zip(p, states))
    return new


def fl_run(method, clients, images, val_frame, cfg: Config, seed, rounds, init_state, arch, crit,
           path=None, ra_beta=0.5, ra_bounds=(0.5, 2.0), max_minutes=None, log=print):
    """Federated training of `arch` from `init_state`.

    clients: {name: {'train': DataFrame, 'local_val': DataFrame}}. Every method trains on 'train' only;
    'local_val' is read only by ra_bal (grade-balanced NLL of the client's updated model).
    Resumable: with `path`, the full state is saved after every round and reloaded on the next call.
    Returns the state dict (history, best_state at the best validation-QWK round, its val probabilities).
    """
    import torch
    assert method in FL_METHODS, method
    dev = device()
    path = Path(path) if path is not None else None
    if path is not None and path.exists():
        st = torch.load(path, map_location='cpu', weights_only=False)
        assert st['method'] == method and st['seed'] == seed and st['arch'] == arch, f'{path}: incompatible run'
    else:
        st = dict(method=method, seed=seed, arch=arch, round=0, global_state=init_state, best_state=None,
                  best_qwk=-np.inf, best_round=0, best_val_probs=None, history=[],
                  clients={n: dict(n_train=len(c['train']), n_local_val=len(c['local_val']),
                                   grades=np.bincount(c['train'].grade, minlength=N_CLASSES).tolist())
                           for n, c in clients.items()})
    if st['round'] >= rounds:
        return st
    names = list(clients)
    model = build_model(arch, pretrained=False).to(dev)
    param_names = {n for n, _ in model.named_parameters()}
    t_start = time.time()
    y_val = val_frame.grade.to_numpy(int)
    for r in range(st['round'] + 1, rounds + 1):
        t0 = time.time()
        states, sizes, steps, losses, scores = [], [], [], [], []
        for i, nm in enumerate(names):
            seed_all(seed * 1000 + r * 10 + i)          # same data order for every method at a given seed/round
            loader = make_loader(clients[nm]['train'], images, True, cfg.FL_BATCH, num_workers=cfg.NUM_WORKERS)
            model.load_state_dict(st['global_state'])
            loss, s = fl_local_train(model, loader, method, st['global_state'], cfg, crit)
            if method == 'ra_bal':
                pv = predict_probs(model, clients[nm]['local_val'], images, flip=False, num_workers=cfg.NUM_WORKERS)
                scores.append(grade_balanced_nll(pv, clients[nm]['local_val'].grade.to_numpy(int)))
            elif method == 'ra_loss':
                scores.append(loss)
            states.append({k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
            sizes.append(len(clients[nm]['train']))
            steps.append(s)
            losses.append(loss)
        if method in ('ra_loss', 'ra_bal'):
            w = ra_weights(sizes, scores, beta=ra_beta, min_ratio=ra_bounds[0], max_ratio=ra_bounds[1])
        else:
            w = np.asarray(sizes, float) / sum(sizes)
        st['global_state'] = fl_aggregate(method, st['global_state'], states, sizes, steps, param_names,
                                          cfg.FL_MOMENTUM, weights=None if method == 'fednova' else w)
        del states
        model.load_state_dict(st['global_state'])
        pv = predict_probs(model, val_frame, images, flip=False, num_workers=cfg.NUM_WORKERS)
        vm = metrics(y_val, pv.argmax(1))
        if vm['qwk'] > st['best_qwk']:
            st['best_qwk'], st['best_round'] = vm['qwk'], r
            st['best_state'] = {k: v.detach().cpu().clone() for k, v in st['global_state'].items()}
            st['best_val_probs'] = pv
        st['history'].append(dict(round=r, seconds=time.time() - t0,
                                  weights=dict(zip(names, map(float, w))), losses=dict(zip(names, map(float, losses))),
                                  scores=dict(zip(names, map(float, scores))) if scores else {},
                                  **{f'val_{k}': v for k, v in vm.items()}))
        st['round'] = r
        if path is not None:
            tmp = path.with_suffix('.tmp')
            torch.save(st, tmp)
            tmp.replace(path)
        if log:
            log(f'[{method} s{seed}] round {r:02d}/{rounds} | val QWK {vm["qwk"]:.4f} | KL1 {vm["KL1_recall"]:.3f} | '
                f'w={np.round(w, 3).tolist()} | {time.time() - t0:.0f}s')
        if max_minutes is not None and (time.time() - t_start) / 60 > max_minutes and r < rounds:
            if log:
                log(f'time budget reached after round {r}; rerun to resume')
            break
    del model
    try:
        torch.cuda.empty_cache()
    except Exception:
        pass
    return st
