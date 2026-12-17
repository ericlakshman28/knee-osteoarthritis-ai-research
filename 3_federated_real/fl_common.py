"""
fl_common.py - real multi-machine federated learning for knee OA KL grading.

Each hospital is a separate Colab machine. They never share images: they only exchange model
weights through a shared Google Drive folder, which acts as the network.

  <ROOT>/config.json                 written once by the server
  <ROOT>/r03/global.pt + global.json  global model for round 3 (server -> hospitals)
  <ROOT>/r03/client_1.pt + .json      hospital 1's update for round 3 (hospital -> server)
  <ROOT>/r03/closed.json              server has aggregated round 3
  <ROOT>/done.json                    training finished

A .json marker is always written AFTER its .pt file is complete, and readers check the
file's size and SHA-256, so nobody reads a half-uploaded file.
"""
import hashlib, json, os, random, re, time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import cohen_kappa_score, confusion_matrix

N_GRADES = 5
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

DEFAULT_CONFIG = dict(
    model="mobilenet_v3_large",   # small (17 MB) so CPU hospitals can take part; "convnext_tiny" (110 MB) with GPUs
    pretrained=True,
    rounds=8,
    local_epochs=1,
    num_clients=3,
    min_clients=2,                # aggregate once this many have sent, if the rest miss the deadline
    round_timeout_min=25,         # how long the server waits for slow or dropped hospitals
    alpha=0.5,                    # Dirichlet label skew between hospitals, as scenario S1 in the paper
    seed=42,
    batch=32,
    lr=1e-4,
    fedprox_mu=0.0,               # 0 = FedAvg; e.g. 0.01 = FedProx
    max_images_per_round=None,    # e.g. 800 to keep CPU rounds short; None = all of the hospital's images
)


# ------------------------------------------------------------------ data
def load_split(root, split):
    """[(path, grade, patient)] for one Kaggle split, sorted so every machine sees the same order."""
    rows = []
    for g in range(N_GRADES):
        for p in sorted((Path(root) / split / str(g)).glob("*.png")):
            m = re.fullmatch(r"(\d+)([LR]|_[12])", p.stem)
            rows.append((str(p), g, m.group(1) if m else p.stem))
    assert rows, f"no images found under {root}/{split}"
    return rows


def partition(rows, num_clients, alpha, seed):
    """Patient-grouped, label-skewed split: for each grade, patients are shared out between hospitals
    with Dirichlet(alpha) proportions, and both knees of a patient go to the same hospital.
    Deterministic, so each hospital can compute its own share from the public data."""
    rng = np.random.default_rng(seed)
    by_patient = {}
    for path, g, pat in rows:
        by_patient.setdefault(pat, []).append((path, g, pat))
    patients_by_grade = {g: [] for g in range(N_GRADES)}
    for pat in sorted(by_patient):
        g = max(r[1] for r in by_patient[pat])               # a patient's highest grade decides its group
        patients_by_grade[g].append(pat)
    owner = {}
    for g in range(N_GRADES):
        pats = patients_by_grade[g]
        rng.shuffle(pats)
        props = rng.dirichlet([alpha] * num_clients)
        cuts = (np.cumsum(props) * len(pats)).astype(int)[:-1]
        for c, chunk in enumerate(np.split(np.array(pats, dtype=object), cuts)):
            for pat in chunk:
                owner[pat] = c
    shares = {c: [] for c in range(num_clients)}
    for pat, lst in by_patient.items():
        shares[owner[pat]].extend(lst)
    return {c: sorted(v) for c, v in shares.items()}


def partition_signature(shares):
    text = json.dumps({str(c): [Path(p).name for p, _, _ in v] for c, v in shares.items()}, sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def preload(rows):
    """Images as 224x224 uint8 arrays in memory, labels as an array."""
    X = np.stack([np.asarray(Image.open(p).convert("L").resize((224, 224), Image.BICUBIC), np.uint8) for p, _, _ in rows])
    y = np.array([g for _, g, _ in rows], np.int64)
    return X, y


def to_batch(X, flip=False):
    x = torch.from_numpy(X).float().div(255).unsqueeze(1).repeat(1, 3, 1, 1)
    if flip:
        x = torch.where(torch.rand(x.shape[0], 1, 1, 1) < 0.5, x.flip(3), x)
    return (x - MEAN) / STD


# ------------------------------------------------------------------ model
def make_model(name, pretrained=True):
    import torchvision.models as tvm
    if name == "mobilenet_v3_large":
        m = tvm.mobilenet_v3_large(weights=tvm.MobileNet_V3_Large_Weights.IMAGENET1K_V2 if pretrained else None)
        m.classifier[3] = nn.Linear(m.classifier[3].in_features, N_GRADES)
    elif name == "convnext_tiny":
        m = tvm.convnext_tiny(weights=tvm.ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None)
        m.classifier[2] = nn.Linear(m.classifier[2].in_features, N_GRADES)
    else:
        raise ValueError(name)
    return m


def train_local(model, X, y, cfg, device, global_state=None):
    """Local training at one hospital: class-balanced cross-entropy, flip augmentation, optional FedProx term."""
    model.to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=0.01)
    counts = np.bincount(y, minlength=N_GRADES).clip(min=1)
    w = torch.tensor((counts.sum() / (N_GRADES * counts)) ** 0.5, dtype=torch.float32, device=device)
    anchor = [p.detach().clone() for p in model.parameters()] if cfg["fedprox_mu"] > 0 else None
    idx_all = np.arange(len(y))
    total, steps = 0.0, 0
    for _ in range(cfg["local_epochs"]):
        idx = np.random.permutation(idx_all)
        if cfg["max_images_per_round"]:
            idx = idx[: cfg["max_images_per_round"]]
        for i in range(0, len(idx), cfg["batch"]):
            b = idx[i:i + cfg["batch"]]
            if len(b) < 2:
                continue
            xb, yb = to_batch(X[b], flip=True).to(device), torch.from_numpy(y[b]).to(device)
            loss = F.cross_entropy(model(xb), yb, weight=w)
            if anchor is not None:
                loss = loss + cfg["fedprox_mu"] / 2 * sum(((p - a) ** 2).sum() for p, a in zip(model.parameters(), anchor))
            opt.zero_grad(); loss.backward(); opt.step()
            total += loss.item(); steps += 1
    return total / max(1, steps), int(min(len(idx_all), cfg["max_images_per_round"] or len(idx_all)))


@torch.no_grad()
def evaluate(model, X, y, device, batch=64):
    model.to(device).eval(); P = []
    for i in range(0, len(y), batch):
        xb = to_batch(X[i:i + batch]).to(device)
        P.append(((F.softmax(model(xb), 1) + F.softmax(model(xb.flip(3)), 1)) / 2).cpu())
    pred = torch.cat(P).numpy().argmax(1)
    cm = confusion_matrix(y, pred, labels=range(N_GRADES)); rec = cm.diagonal() / cm.sum(1).clip(min=1)
    return dict(qwk=round(float(cohen_kappa_score(y, pred, weights="quadratic")), 4),
                accuracy=round(float((y == pred).mean()), 4), kl1_recall=round(float(rec[1]), 4))


def fedavg(states, weights):
    """Weighted average of float tensors; integer buffers (BatchNorm counters) are copied from the first."""
    tot = float(sum(weights)); out = {}
    for k, v in states[0].items():
        if v.is_floating_point():
            out[k] = sum(s[k].float() * (w / tot) for s, w in zip(states, weights)).to(v.dtype)
        else:
            out[k] = v.clone()
    return out


# ------------------------------------------------------------------ exchange through the shared folder
def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def put(state, pt_path, meta):
    """Write a state dict, then its marker. Returns (bytes, seconds)."""
    pt_path = Path(pt_path); pt_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time(); tmp = pt_path.with_suffix(".tmp")
    torch.save(state, tmp); os.replace(tmp, pt_path)
    meta = dict(meta, bytes=pt_path.stat().st_size, sha256=sha256(pt_path), written_at=time.time())
    mtmp = pt_path.with_suffix(".json.tmp"); mtmp.write_text(json.dumps(meta)); os.replace(mtmp, pt_path.with_suffix(".json"))
    return meta["bytes"], time.time() - t0


def ready(pt_path):
    """The marker exists and the .pt file matches it (size and hash): safe to read."""
    pt_path = Path(pt_path); mj = pt_path.with_suffix(".json")
    try:
        meta = json.loads(mj.read_text())
        return meta if pt_path.stat().st_size == meta["bytes"] and sha256(pt_path) == meta["sha256"] else None
    except Exception:
        return None


def get(pt_path):
    t0 = time.time()
    state = torch.load(pt_path, map_location="cpu", weights_only=True)
    return state, time.time() - t0


def refresh(folder):
    """Listing a folder nudges Google Drive's sync on Colab to show files written by other machines."""
    try:
        os.listdir(folder)
    except Exception:
        pass


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


# ------------------------------------------------------------------ the two roles
def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def run_server(root, data_root, cfg, device, poll_s=10):
    """Coordinates the rounds: posts the global model, waits for hospitals, averages, evaluates.
    Re-running after a disconnect resumes from the last finished round."""
    import pandas as pd
    t_run = time.time()
    root = Path(root); root.mkdir(parents=True, exist_ok=True)
    assert not (root / "done.json").exists(), f"{root} already holds a finished run: choose a new RUN name"
    seed_all(cfg["seed"])
    shares = partition(load_split(data_root, "train"), cfg["num_clients"], cfg["alpha"], cfg["seed"])
    grades = {c: np.bincount([g for _, g, _ in v], minlength=N_GRADES).tolist() for c, v in shares.items()}
    cfg = dict(cfg, partition_signature=partition_signature(shares), grades_per_hospital=grades)
    if (root / "config.json").exists():
        old = json.loads((root / "config.json").read_text())
        assert old["partition_signature"] == cfg["partition_signature"], "config differs from the run in this folder"
        cfg = old; log("resuming the run in", root)
    else:
        (root / "config.json").write_text(json.dumps(cfg, indent=1))
    for c, g in grades.items():
        log(f"hospital {c}: {sum(g)} images, grades KL0-4 = {g}")
    Xv, yv = preload(load_split(data_root, "val")); Xt, yt = preload(load_split(data_root, "test"))
    K, model = cfg["num_clients"], make_model(cfg["model"], cfg["pretrained"])

    start = 0
    while (root / f"r{start:02d}" / "closed.json").exists():
        start += 1
    if start == 0 and not ready(root / "r00" / "global.pt"):
        b, s = put(model.state_dict(), root / "r00" / "global.pt", dict(round=0))
        log(f"posted the starting model ({b / 1e6:.1f} MB, {s:.1f} s)")
    rows = [json.loads((root / f"r{r:02d}" / "closed.json").read_text()) for r in range(start)]

    for r in range(start, cfg["rounds"]):
        rd = root / f"r{r:02d}"; t0 = time.time(); log(f"round {r}: waiting for hospitals")
        while True:
            refresh(rd)
            arrived = [c for c in range(K) if ready(rd / f"client_{c}.pt")]
            waited = time.time() - t0
            if len(arrived) == K or (waited > cfg["round_timeout_min"] * 60 and len(arrived) >= cfg["min_clients"]):
                break
            time.sleep(poll_s)
        metas = [ready(rd / f"client_{c}.pt") for c in arrived]
        t1 = time.time()
        states = [get(rd / f"client_{c}.pt")[0] for c in arrived]
        new = fedavg(states, [m["n"] for m in metas]); agg_s = time.time() - t1
        model.load_state_dict(new); val = evaluate(model, Xv, yv, device)
        row = dict(round=r, hospitals=arrived, dropped=[c for c in range(K) if c not in arrived],
                   wait_s=round(waited, 1), aggregate_s=round(agg_s, 1),
                   upload_mb=round(sum(m["bytes"] for m in metas) / 1e6, 1),
                   train_s={str(m["client"]): m["train_s"] for m in metas},
                   upload_s={str(m["client"]): m["upload_s"] for m in metas},
                   download_s={str(m["client"]): m["download_s"] for m in metas},
                   **{f"val_{k}": v for k, v in val.items()})
        nxt = root / f"r{r + 1:02d}" / "global.pt" if r + 1 < cfg["rounds"] else root / "final" / "global.pt"
        put(new, nxt, dict(round=r + 1))
        (rd / "closed.json").write_text(json.dumps(row))
        rows.append(row)
        log(f"round {r}: {len(arrived)}/{K} hospitals, dropped {row['dropped']}, waited {waited:.0f} s | "
            f"val QWK {val['qwk']:.3f} acc {val['accuracy']:.3f} KL1 {val['kl1_recall']:.3f}")

    test = evaluate(model, Xt, yt, device)
    summary = dict(test=test, rounds=rows, config=cfg,
                   wall_minutes=round((time.time() - t_run) / 60, 1),
                   waiting_minutes=round(sum(r["wait_s"] for r in rows) / 60, 1),
                   total_upload_mb=round(sum(r["upload_mb"] for r in rows), 1))
    (root / "done.json").write_text(json.dumps(summary, indent=1))
    pd.DataFrame(rows).to_csv(root / "rounds.csv", index=False)
    log(f"finished: test QWK {test['qwk']:.3f}, accuracy {test['accuracy']:.3f}, KL1 recall {test['kl1_recall']:.3f}")
    return summary


def run_client(root, data_root, cid, device, skip_rounds=(), poll_s=10):
    """One hospital: downloads the global model, trains on its own images only, uploads the update.
    It catches up if it missed rounds, so it can rejoin after a disconnect."""
    root = Path(root); log(f"hospital {cid}: waiting for the server's config")
    while not (root / "config.json").exists():
        refresh(root); time.sleep(poll_s)
    cfg = json.loads((root / "config.json").read_text())
    seed_all(cfg["seed"] + 1000 + cid)
    shares = partition(load_split(data_root, "train"), cfg["num_clients"], cfg["alpha"], cfg["seed"])
    assert partition_signature(shares) == cfg["partition_signature"], "my data split differs from the server's"
    X, y = preload(shares[cid])
    log(f"hospital {cid}: {len(y)} of my own images, grades KL0-4 = {np.bincount(y, minlength=N_GRADES).tolist()}")
    model, r = make_model(cfg["model"], pretrained=False), 0
    while True:
        refresh(root)
        if (root / "done.json").exists():
            log(f"hospital {cid}: training finished"); return
        posted = [int(p.name[1:]) for p in root.glob("r[0-9][0-9]") if ready(p / "global.pt")]
        latest = max(posted, default=-1)
        if latest < r:
            time.sleep(poll_s); continue
        if latest > r:
            log(f"hospital {cid}: catching up from round {r} to round {latest}"); r = latest
        rd = root / f"r{r:02d}"
        if (rd / "closed.json").exists() or ready(rd / f"client_{cid}.pt"):
            r += 1; continue
        if r in skip_rounds:
            log(f"hospital {cid}: sitting out round {r} (dropout test)"); r += 1; continue
        state, dl_s = get(rd / "global.pt"); model.load_state_dict(state)
        t0 = time.time(); loss, n = train_local(model, X, y, cfg, device); train_s = time.time() - t0
        meta = dict(round=r, client=cid, n=n, loss=round(loss, 4), train_s=round(train_s, 1), download_s=round(dl_s, 1))
        b, up_s = put(model.state_dict(), rd / f"client_{cid}.pt", dict(meta, upload_s=0.0))
        mj = rd / f"client_{cid}.json"; m = json.loads(mj.read_text()); m["upload_s"] = round(up_s, 1)
        tmp = mj.with_suffix(".json.tmp"); tmp.write_text(json.dumps(m)); os.replace(tmp, mj)
        log(f"hospital {cid}: round {r} sent ({b / 1e6:.1f} MB) | loss {loss:.3f} | train {train_s:.0f} s, "
            f"download {dl_s:.1f} s, upload {up_s:.1f} s")
        r += 1
