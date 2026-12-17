"""
TEIFNet: a dual-view, ordinal network for Kellgren-Lawrence grading.

Design (each part targets a weakness found in the main project):
  1. Global branch   - ConvNeXt-T sees the whole knee (overall shape, alignment).
  2. Joint branch    - a second ConvNeXt-T sees a zoomed crop of the joint space,
                       where KL1 signs (possible osteophytes, early narrowing) are small.
  3. Gated fusion    - a learned gate decides, per feature, how much to trust each view.
  4. Ordinal head    - CORAL head: predicts P(grade > k) for k = 0..3, so the model
                       knows the grades are ordered (KL2 lies between KL1 and KL3).

Modes (--mode)
  v1 pilot:  full | global_only | joint_only | softmax_head | baseline
  v2:        v2          two views + gated fusion + softmax head + ordinal (EMD) loss
                         + auxiliary per-view heads (deep supervision) + EMA weights
             v2_baseline single-view ConvNeXt-T with the SAME v2 recipe (fair control)
             v2_noaux    v2 without the auxiliary heads (ablation)
             v2_noemd    v2 without the ordinal EMD loss (ablation)
  v3:        v3          v2, with four changes aimed at the reasons v2 tied with its control:
                         (a) KL1-weighted loss: a missed KL1 knee costs 2x more (the headline problem)
                         (b) different branches: EfficientNetV2-S on the joint crop, ConvNeXt-T on the
                             whole knee, so the two views do not learn the same features
                         (c) CLAHE contrast enhancement on the joint crop, to bring out joint margins
                         (d) view dropout: in training one view is sometimes hidden, so the gate cannot
                             ignore the joint branch; plus stronger brightness/contrast/blur augmentation
                             for robustness to other hospitals' X-rays
             v3_baseline single-view ConvNeXt-T with the SAME v3 loss and augmentation (fair control)
  Point decoder: argmax for softmax heads, median (count of P(y>k) > 0.5) for CORAL heads.
  Epoch selection: validation QWK of that point decoder, EMA weights for v2 modes.
Run every mode with the same splits and seeds to show which part helps.

Data, either:
  --data_root  folder in the Kaggle layout: <root>/{train,val,test}/{0,1,2,3,4}/*.png
  --split_csv  CSV with columns path,label,split (split = train/val/test) and optionally
               patient, e.g. built from your patient-grouped folds so no patient crosses splits.

Example (Colab, GPU runtime):
  !python teifnet.py --data_root /content/kaggle_knee --mode full --seed 0 --epochs 15
Quick test on 10% of the data (about 10 minutes on a T4):
  !python teifnet.py --data_root /content/kaggle_knee --frac 0.1 --epochs 5
Outputs (in --out_dir): best weights, val/test probabilities (.npz), metrics (.json).
"""
import argparse, json, math, os, random, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import cohen_kappa_score, confusion_matrix
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T
from torchvision.models import convnext_tiny, ConvNeXt_Tiny_Weights, efficientnet_v2_s, EfficientNet_V2_S_Weights

N_GRADES = 5
V2 = {"v2": dict(views="both", aux=0.3, emd=1.0), "v2_baseline": dict(views="global", aux=0.0, emd=1.0),
      "v2_noaux": dict(views="both", aux=0.0, emd=1.0), "v2_noemd": dict(views="both", aux=0.3, emd=0.0)}
V3 = {"v3": dict(views="both", aux=0.3, emd=1.0), "v3_baseline": dict(views="global", aux=0.0, emd=1.0)}
V3_EXTRA = dict(kl1_boost=2.0, joint_arch="efficientnet_v2_s", clahe=True, view_drop=0.15, strong_aug=True)
V2.update(V3)                                      # v3 modes reuse the v2 machinery (EMA, aux heads, EMD loss)
is_v3 = lambda mode: mode in V3
SOFTMAX_MODES = ("softmax_head", "baseline") + tuple(V2)
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


# ----------------------------------------------------------------------------- data
def joint_crop(img: Image.Image, box=(0.10, 0.25, 0.90, 0.75)) -> Image.Image:
    """Zoom on the joint space. Kaggle OAI crops are centred on the joint, so the
    central horizontal band (25-75% of height, 10-90% of width) holds the tibiofemoral gap."""
    w, h = img.size
    l, t, r, b = box
    return img.crop((int(l * w), int(t * h), int(r * w), int(b * h)))


def clahe(img: Image.Image) -> Image.Image:
    """Local contrast enhancement (CLAHE), applied to the joint crop in v3 (training and testing alike)."""
    import cv2
    g = np.asarray(img.convert("L"))
    g = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(g)
    return Image.fromarray(g).convert("RGB")


class RandomGamma:
    def __init__(self, lo=0.7, hi=1.4, p=0.5):
        self.lo, self.hi, self.p = lo, hi, p

    def __call__(self, img):
        if random.random() < self.p:
            return T.functional.adjust_gamma(img, random.uniform(self.lo, self.hi))
        return img


def train_aug(mode):
    if is_v3(mode) and V3_EXTRA["strong_aug"]:    # stronger: other scanners differ in exposure and sharpness
        return T.Compose([T.RandomHorizontalFlip(), T.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.9, 1.1)),
                          T.ColorJitter(brightness=0.3, contrast=0.3), RandomGamma(),
                          T.RandomApply([T.GaussianBlur(3, sigma=(0.1, 1.0))], p=0.2),
                          T.RandomAdjustSharpness(2.0, p=0.2), T.RandomAutocontrast(p=0.2)])
    return T.Compose([T.RandomHorizontalFlip(), T.RandomAffine(degrees=7, translate=(0.03, 0.03), scale=(0.95, 1.05)),
                      T.ColorJitter(brightness=0.15, contrast=0.15)])


def make_pair(img, mode, size=224):
    """Whole-knee tensor and joint-crop tensor for one (already augmented) RGB image. Used in training
    and by the external-test notebook, so preprocessing is identical everywhere."""
    to_tensor = T.Compose([T.Resize((size, size)), T.ToTensor(), T.Normalize(MEAN, STD)])
    crop = joint_crop(img)
    if is_v3(mode) and V3_EXTRA["clahe"]:
        crop = clahe(crop)
    return to_tensor(img), to_tensor(crop)


class KneeDataset(Dataset):
    def __init__(self, df, train, size=224, mode="v2"):
        self.paths, self.labels = df["path"].tolist(), df["label"].astype(int).tolist()
        self.shared_aug = train_aug(mode) if train else T.Compose([])   # same augmentation for both views
        self.size, self.mode = size, mode

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert("L").convert("RGB")
        img = self.shared_aug(img)
        full, crop = make_pair(img, self.mode, self.size)
        return full, crop, self.labels[i]


def load_splits(args):
    if args.split_csv:
        df = pd.read_csv(args.split_csv)
    else:
        rows = []
        for split in ["train", "val", "test"]:
            for g in range(N_GRADES):
                for p in sorted((Path(args.data_root) / split / str(g)).glob("*")):
                    if p.suffix.lower() in {".png", ".jpg", ".jpeg"}:
                        rows.append((str(p), g, split))
        df = pd.DataFrame(rows, columns=["path", "label", "split"])
    out = {s: df[df.split == s].reset_index(drop=True) for s in ["train", "val", "test"]}
    if args.frac < 1:                              # small stratified slice for quick tests
        out = {s: d.groupby("label", group_keys=False).apply(
                   lambda g: g.sample(max(1, round(len(g) * args.frac)), random_state=args.seed)).reset_index(drop=True)
               for s, d in out.items()}
    return out


# ---------------------------------------------------------------------------- model
def backbone(pretrained, arch="convnext_tiny"):
    """Returns (network without its classifier, feature size)."""
    if arch == "efficientnet_v2_s":
        m = efficientnet_v2_s(weights=EfficientNet_V2_S_Weights.IMAGENET1K_V1 if pretrained else None)
        m.classifier = nn.Identity()               # global-average-pooled features, 1280
        return m, 1280
    m = convnext_tiny(weights=ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None)
    m.classifier[2] = nn.Identity()               # keep LayerNorm + flatten, output 768
    return m, 768


class CoralHead(nn.Module):
    """Ordinal (CORAL) head: one shared weight vector, 4 ordered biases.
    Output: 4 logits for P(y > k). Rank-consistent by construction."""
    def __init__(self, d, n=N_GRADES):
        super().__init__()
        self.fc = nn.Linear(d, 1, bias=False)
        self.bias = nn.Parameter(torch.arange(n - 1, 0, -1).float() / (n - 1))

    def forward(self, z):
        return self.fc(z) + self.bias


def coral_to_probs(logits):
    s = torch.sigmoid(logits)                      # P(y > k), k = 0..3
    s = torch.cummin(s, dim=1).values              # guard monotonicity
    ones, zeros = torch.ones_like(s[:, :1]), torch.zeros_like(s[:, :1])
    cum = torch.cat([ones, s, zeros], dim=1)      # P(y > -1) = 1 ... P(y > 4) = 0
    p = (cum[:, :-1] - cum[:, 1:]).clamp_min(0)
    return p / p.sum(1, keepdim=True)


class TEIFNet(nn.Module):
    def __init__(self, mode="full", pretrained=True, d=256):
        super().__init__()
        self.mode = mode
        views = V2[mode]["views"] if mode in V2 else None
        self.use_global = mode in ("full", "global_only", "softmax_head", "baseline") or views in ("both", "global")
        self.use_joint = mode in ("full", "joint_only", "softmax_head") or views == "both"
        self.aux = mode in V2 and V2[mode]["aux"] > 0 and self.use_global and self.use_joint
        jarch = V3_EXTRA["joint_arch"] if is_v3(mode) else "convnext_tiny"
        self.view_drop = V3_EXTRA["view_drop"] if is_v3(mode) else 0.0
        self.g, dg = backbone(pretrained) if self.use_global else (None, 768)
        self.j, dj = backbone(pretrained, jarch) if self.use_joint else (None, 768)
        if self.use_global and self.use_joint:
            self.proj_g, self.proj_j = nn.Linear(dg, d), nn.Linear(dj, d)
            self.gate = nn.Sequential(nn.Linear(2 * d, d), nn.Sigmoid())
        else:
            self.proj = nn.Linear(768, d)
        self.drop = nn.Dropout(0.2)
        self.head = nn.Linear(d, N_GRADES) if mode in SOFTMAX_MODES else CoralHead(d)
        if self.aux:                               # one classifier per view: both views must learn on their own
            self.aux_g, self.aux_j = nn.Linear(d, N_GRADES), nn.Linear(d, N_GRADES)

    def features(self, full, crop):
        if self.use_global and self.use_joint:
            a, b = F.gelu(self.proj_g(self.g(full))), F.gelu(self.proj_j(self.j(crop)))
            w = self.gate(torch.cat([a, b], 1))    # per-feature trust in the global view
            z = w * a + (1 - w) * b
            if self.training and self.view_drop > 0:   # v3: sometimes hide one view, so both must be useful
                r = torch.rand(z.shape[0], 1, device=z.device)
                z = torch.where(r < self.view_drop, b, torch.where(r < 2 * self.view_drop, a, z))
            self.last_gate = w.detach().mean(1)
            return z, a, b
        x = self.g(full) if self.use_global else self.j(crop)
        return F.gelu(self.proj(x)), None, None

    def forward(self, full, crop, with_aux=False):
        z, a, b = self.features(full, crop)
        out = self.head(self.drop(z))
        if with_aux and self.aux:
            return out, self.aux_g(self.drop(a)), self.aux_j(self.drop(b))
        return out

    def probs(self, out):
        return F.softmax(out, 1) if self.mode in SOFTMAX_MODES else coral_to_probs(out)


def emd_loss(logits, y):
    """Squared earth mover's distance between predicted and true grade distributions:
    predicting KL3 for a KL1 knee costs more than predicting KL2 (ordinal-aware)."""
    cdf_p = torch.cumsum(F.softmax(logits, 1), 1)
    cdf_y = torch.cumsum(F.one_hot(y, N_GRADES).float(), 1)
    return ((cdf_p - cdf_y) ** 2).sum(1).mean()


def loss_fn(mode, out, y, class_w):
    if mode in V2:
        cfg = V2[mode]
        main, aux = (out[0], out[1:]) if isinstance(out, tuple) else (out, ())
        ce = lambda o: F.cross_entropy(o.float(), y, weight=class_w, label_smoothing=0.05)
        loss = ce(main) + cfg["emd"] * emd_loss(main.float(), y)
        return loss + sum(cfg["aux"] * ce(o) for o in aux)
    if mode in SOFTMAX_MODES:
        return F.cross_entropy(out, y, weight=class_w)
    levels = (y[:, None] > torch.arange(N_GRADES - 1, device=y.device)[None]).float()
    w = class_w[y][:, None]                        # class-balanced, so KL1 is not ignored
    return (F.binary_cross_entropy_with_logits(out, levels, reduction="none") * w).mean()


# -------------------------------------------------------------------------- metrics
def metrics(y, pred):
    cm = confusion_matrix(y, pred, labels=range(N_GRADES))
    rec = cm.diagonal() / cm.sum(1).clip(min=1)
    return dict(qwk=float(cohen_kappa_score(y, pred, weights="quadratic")),
                accuracy=float((y == pred).mean()), kl1_recall=float(rec[1]),
                recall_per_grade=[float(r) for r in rec])


def point_decode(P, mode):
    """argmax for softmax heads; median grade (the standard CORAL rule) for ordinal heads."""
    if mode in SOFTMAX_MODES:
        return P.argmax(1)
    return ((1 - np.cumsum(P, 1))[:, :-1] > 0.5).sum(1)


def tune_cuts(P, y, grid=61, passes=3):
    """QWK-tuned cut-points on the expected grade (the project's best decoder)."""
    ev, cuts = P @ np.arange(N_GRADES), np.array([.5, 1.5, 2.5, 3.5])
    for _ in range(passes):
        for k in range(4):
            lo = cuts[k - 1] + .05 if k else -.5
            hi = cuts[k + 1] - .05 if k < 3 else 4.5
            best, bc = -np.inf, cuts[k]
            for c in np.linspace(lo, hi, grid):
                t = cuts.copy(); t[k] = c
                q = cohen_kappa_score(y, np.digitize(ev, t), weights="quadratic")
                if q > best: best, bc = q, c
            cuts[k] = bc
    return cuts


@torch.no_grad()
def predict(model, loader, device, tta=True):
    model.eval(); P, Y = [], []
    for full, crop, y in loader:
        full, crop = full.to(device), crop.to(device)
        p = model.probs(model(full, crop))
        if tta:
            p = (p + model.probs(model(full.flip(3), crop.flip(3)))) / 2
        P.append(p.float().cpu()); Y.append(y)
    return torch.cat(P).numpy(), torch.cat(Y).numpy()


# ---------------------------------------------------------------------------- train
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root"); ap.add_argument("--split_csv")
    ap.add_argument("--mode", default="full", choices=["full", "global_only", "joint_only", "softmax_head", "baseline", *V2])
    ap.add_argument("--epochs", type=int, default=15); ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--size", type=int, default=224); ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--no_pretrained", action="store_true"); ap.add_argument("--max_batches", type=int, default=0)
    ap.add_argument("--frac", type=float, default=1.0, help="use this fraction of each split (e.g. 0.1 for a quick test)")
    ap.add_argument("--out_dir", default="teifnet_runs")
    args = ap.parse_args()
    assert args.data_root or args.split_csv, "give --data_root or --split_csv"

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(args.out_dir) / f"{args.mode}_seed{args.seed}"; out.mkdir(parents=True, exist_ok=True)

    sp = load_splits(args)
    print({k: len(v) for k, v in sp.items()}, "| device:", device)
    dl = lambda s, tr: DataLoader(KneeDataset(sp[s], tr, args.size, args.mode), batch_size=args.batch, shuffle=tr,
                                  num_workers=args.workers, pin_memory=device == "cuda", drop_last=tr)
    train_dl, val_dl, test_dl = dl("train", True), dl("val", False), dl("test", False)

    counts = np.bincount(sp["train"].label, minlength=N_GRADES).clip(min=1)
    class_w = torch.tensor((counts.sum() / (N_GRADES * counts)) ** 0.5, dtype=torch.float32, device=device)
    if is_v3(args.mode):
        class_w[1] *= V3_EXTRA["kl1_boost"]        # v3: missing a KL1 knee costs more
    print("class weights:", [round(float(c), 2) for c in class_w])

    model = TEIFNet(args.mode, pretrained=not args.no_pretrained).to(device)
    bb = [p for n, p in model.named_parameters() if n.startswith(("g.", "j."))]
    rest = [p for n, p in model.named_parameters() if not n.startswith(("g.", "j."))]
    opt = torch.optim.AdamW([{"params": bb, "lr": args.lr}, {"params": rest, "lr": args.lr * 10}], weight_decay=0.05)
    steps = args.epochs * (args.max_batches or len(train_dl))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 200) * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
    scaler = torch.amp.GradScaler(enabled=device == "cuda")
    from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
    ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(0.999), use_buffers=True) if args.mode in V2 else None
    evaluated = lambda: ema.module if ema is not None else model

    best_qwk, log = -1, []
    for ep in range(args.epochs):
        model.train(); t0, tot = time.time(), 0.0
        for i, (full, crop, y) in enumerate(train_dl):
            if args.max_batches and i >= args.max_batches: break
            full, crop, y = full.to(device), crop.to(device), y.to(device)
            with torch.autocast(device_type=device, dtype=torch.float16, enabled=device == "cuda"):
                o = model(full, crop, with_aux=True)
            loss = loss_fn(args.mode, o if isinstance(o, tuple) else o.float(), y, class_w)
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward()
            scaler.unscale_(opt); nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sched.step(); tot += loss.item()
            if ema is not None: ema.update_parameters(model)
        Pv, yv = predict(evaluated(), val_dl, device, tta=False)
        m = metrics(yv, point_decode(Pv, args.mode))
        log.append(dict(epoch=ep + 1, loss=tot / max(1, i), **{k: m[k] for k in ("qwk", "accuracy", "kl1_recall")}))
        print(f"ep {ep+1:02d} loss {log[-1]['loss']:.4f} | val QWK {m['qwk']:.4f} acc {m['accuracy']:.4f} "
              f"KL1 {m['kl1_recall']:.4f} | {time.time()-t0:.0f}s")
        if m["qwk"] > best_qwk:                     # select on validation only, never test
            best_qwk = m["qwk"]; torch.save(evaluated().state_dict(), out / "best.pt")

    model.load_state_dict(torch.load(out / "best.pt", map_location=device))
    Pv, yv = predict(model, val_dl, device); Pt, yt = predict(model, test_dl, device)
    cuts = tune_cuts(Pv, yv)                        # fitted on validation, applied to test
    res = dict(args=vars(args), best_val_qwk=best_qwk, cuts=cuts.tolist(), log=log,
               test_argmax=metrics(yt, Pt.argmax(1)), test_point=metrics(yt, point_decode(Pt, args.mode)),
               test_qwk_cuts=metrics(yt, np.digitize(Pt @ np.arange(N_GRADES), cuts)))
    extra = {"test_patient": sp["test"]["patient"].astype(str).values} if "patient" in sp["test"] else {}
    np.savez(out / "predictions.npz", val_probs=Pv, val_y=yv, test_probs=Pt, test_y=yt, cuts=cuts, **extra)
    (out / "metrics.json").write_text(json.dumps(res, indent=2))
    for k in ("test_point", "test_qwk_cuts"):
        r = res[k]; print(f"{k:14s} QWK {r['qwk']:.4f} | acc {r['accuracy']:.4f} | KL1 recall {r['kl1_recall']:.4f}")
    print("saved to", out)


if __name__ == "__main__":
    main()
