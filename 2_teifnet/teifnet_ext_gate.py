# %% [markdown]
# # TEIFNet: external test and gate analysis (exploratory)
# **Runtime → Change runtime type → T4 GPU**, then **Runtime → Run all**. About 15–25 minutes. No training.
#
# This notebook uses the TEIFNet runs you already trained (`kneenet_runs_v2` on Drive) and answers two questions:
# 1. **External test:** on the independent Mendeley set (1,361 images, Expert I, same crop rule as the main study),
#    does TEIFNet generalise better than its single-view control? (The main Swin-T ensemble fell to QWK 0.668.)
# 2. **Gate analysis:** TEIFNet's gate decides, feature by feature, how much to trust the whole-knee view
#    versus the joint-space zoom. Does it lean on the joint view for early grades (KL1)? And which branch's own
#    auxiliary head finds more KL1 knees?
#
# Nothing is retrained and nothing is tuned on the external set: the decoders are argmax and the QWK cut-points
# already fitted on the validation fold. The gate analysis uses the **validation fold**, not the test set.
# Send back the output of the last cell ("SUMMARY").

# %%
import os, sys, json, time
from pathlib import Path
SMOKE = os.environ.get('TEIF_SMOKE') == '1'
if not SMOKE:
    from google.colab import drive; drive.mount('/content/drive')
PROJECT = Path(os.environ.get('TEIF_PROJECT', '/content/drive/MyDrive/Knee_OA_Final_Project/research_upgrade_v2'))
RUNS = Path(os.environ.get('TEIF_RUNS', '/content/drive/MyDrive/kneenet_runs_v2'))   # your saved TEIFNet runs
VAL_FOLD, SEEDS, N_BOOT = 0, [0, 1, 2], (50 if SMOKE else 2000)
DEST = RUNS / 'external_and_gate'; DEST.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(PROJECT / 'code'))
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
import matplotlib; matplotlib.use('Agg') if SMOKE else None
import matplotlib.pyplot as plt
from PIL import Image
from sklearn.metrics import cohen_kappa_score, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold
from torchvision import transforms as T
from torchvision.models import convnext_tiny
import knee_oa_common as K
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
missing = [f'{m}_seed{s}' for m in ('v2', 'v2_baseline') for s in SEEDS if not (RUNS / f'{m}_seed{s}' / 'best.pt').exists()]
assert not missing, f'Missing runs in {RUNS}: {missing}'
print('device:', DEVICE, '| runs:', RUNS, '| results will be saved to', DEST)

# %% [markdown]
# ## 1. TEIFNet definition (identical to `teifnet.py`, so the saved weights load exactly)

# %%
N_GRADES = 5
V2 = {"v2": dict(views="both", aux=0.3), "v2_baseline": dict(views="global", aux=0.0)}
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]

def joint_crop(img, box=(0.10, 0.25, 0.90, 0.75)):
    w, h = img.size; l, t, r, b = box
    return img.crop((int(l * w), int(t * h), int(r * w), int(b * h)))

def backbone():
    m = convnext_tiny(weights=None); m.classifier[2] = nn.Identity(); return m

class TEIFNet(nn.Module):
    def __init__(self, mode, d=256):
        super().__init__()
        views = V2[mode]["views"]; self.mode = mode
        self.use_global, self.use_joint = views in ("both", "global"), views == "both"
        self.aux = V2[mode]["aux"] > 0 and self.use_global and self.use_joint
        self.g = backbone(); self.j = backbone() if self.use_joint else None
        if self.use_joint:
            self.proj_g, self.proj_j = nn.Linear(768, d), nn.Linear(768, d)
            self.gate = nn.Sequential(nn.Linear(2 * d, d), nn.Sigmoid())
        else:
            self.proj = nn.Linear(768, d)
        self.drop = nn.Dropout(0.2); self.head = nn.Linear(d, N_GRADES)
        if self.aux:
            self.aux_g, self.aux_j = nn.Linear(d, N_GRADES), nn.Linear(d, N_GRADES)

    def run(self, full, crop):
        """Returns grade logits, the mean gate value per image (trust in the whole-knee view; 0.5 = equal)
        and the two auxiliary heads' logits (whole-knee branch alone, joint branch alone)."""
        if self.use_joint:
            a, b = F.gelu(self.proj_g(self.g(full))), F.gelu(self.proj_j(self.j(crop)))
            w = self.gate(torch.cat([a, b], 1))
            z = w * a + (1 - w) * b
            return self.head(z), w.mean(1), self.aux_g(a), self.aux_j(b)
        return self.head(F.gelu(self.proj(self.g(full)))), None, None, None

def load_net(mode, seed):
    m = TEIFNet(mode)
    m.load_state_dict(torch.load(RUNS / f'{mode}_seed{seed}' / 'best.pt', map_location='cpu'), strict=True)
    return m.to(DEVICE).eval()

to_tensor = T.Compose([T.Resize((224, 224)), T.ToTensor(), T.Normalize(MEAN, STD)])
def pair(img):                                   # img: PIL grayscale
    img = img.convert('L').convert('RGB'); return to_tensor(img), to_tensor(joint_crop(img))

@torch.no_grad()
def run_images(model, pils, batch=64):
    """Flip-TTA probabilities (as in teifnet.py), plus gate and per-branch probabilities (no TTA needed for those)."""
    P, G, PG, PJ = [], [], [], []
    for i in range(0, len(pils), batch):
        xs = [pair(p) for p in pils[i:i + batch]]
        full = torch.stack([x[0] for x in xs]).to(DEVICE); crop = torch.stack([x[1] for x in xs]).to(DEVICE)
        o, w, ag, aj = model.run(full, crop); o2 = model.run(full.flip(3), crop.flip(3))[0]
        P.append(((F.softmax(o, 1) + F.softmax(o2, 1)) / 2).cpu())
        if w is not None:
            G.append(w.cpu()); PG.append(F.softmax(ag, 1).cpu()); PJ.append(F.softmax(aj, 1).cpu())
    cat = lambda L: torch.cat(L).numpy() if L else None
    return cat(P), cat(G), cat(PG), cat(PJ)

def metrics(y, pred):
    cm = confusion_matrix(y, pred, labels=range(N_GRADES)); rec = cm.diagonal() / cm.sum(1).clip(min=1)
    return dict(qwk=float(cohen_kappa_score(y, pred, weights='quadratic')), accuracy=float((y == pred).mean()),
                kl1_recall=float(rec[1]), recall_per_grade=[round(float(r), 3) for r in rec])
decode_cuts = lambda P, cuts: np.digitize(P @ np.arange(N_GRADES), cuts)
print('model code ready')

# %% [markdown]
# ## 2. External set: the same kept images and the same frozen crop rule as the main study

# %%
ext_dir = PROJECT / 'track_a' / '1E_external'
rule = json.loads((ext_dir / 'crop_rule.json').read_text())['rule']
pairs = pd.read_csv(ext_dir / 'external_pairs.csv'); pairs['exclude'] = pairs['exclude'].fillna('')
EXT = pairs[pairs.exclude == ''].reset_index(drop=True)

def crop_knee(a, side_frac, center_y, center_x):   # identical to the main study's crop
    h, w = a.shape; s = int(round(side_frac * min(h, w)))
    y0 = int(np.clip(round(center_y * h - s / 2), 0, h - s)); x0 = int(np.clip(round(center_x * w - s / 2), 0, w - s))
    return Image.fromarray(a[y0:y0 + s, x0:x0 + s]).resize((224, 224), Image.BICUBIC)

EXT_IMG = [crop_knee(np.asarray(Image.open(p).convert('L')), **rule) for p in EXT.path]
Y_EXT = EXT.expert_I.astype(int).to_numpy()
print(f'external images: {len(EXT_IMG)} (expected 1,361) | grade mix:', np.bincount(Y_EXT, minlength=5))

# %% [markdown]
# ## 3. Internal validation fold (the same patient-grouped fold the runs used for validation)

# %%
ROOT = Path(os.environ['TEIF_DATA']) if os.environ.get('TEIF_DATA') else K.download_kaggle_root()
data = K.load_kaggle_dataset(ROOT)
if not SMOKE:
    assert data.data_sig == K.EXPECTED_DATA_SIG, 'Data signature changed'
ALL, TEST = data.frame.reset_index(drop=True), data.test.reset_index(drop=True)
DEV = ALL[~ALL.rel.isin(set(TEST.rel))].reset_index(drop=True)
fold = np.zeros(len(DEV), int)
for f, (_, idx) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=0).split(DEV, DEV.grade, DEV.patient)):
    fold[idx] = f
VAL = DEV[fold == VAL_FOLD].reset_index(drop=True)
VAL_IMG = [Image.open(Path(ROOT) / r) for r in VAL.rel]
Y_VAL = VAL.grade.astype(int).to_numpy()
# check this is the same validation set the runs saw
saved_yv = np.load(RUNS / 'v2_seed0' / 'predictions.npz')['val_y']
assert len(saved_yv) == len(Y_VAL) and (np.sort(saved_yv) == np.sort(Y_VAL)).all(), 'validation fold does not match the saved runs'
print(f'validation fold: {len(VAL)} images, matches the saved runs')

# %% [markdown]
# ## 4. Run both models (3 seeds each) on the external set and the validation fold

# %%
out = {}
for mode in ('v2', 'v2_baseline'):
    ext_p, val_p, gate_e, gate_v, pg_v, pj_v, pg_e, pj_e, cuts = [], [], [], [], [], [], [], [], []
    for s in SEEDS:
        t0 = time.time(); m = load_net(mode, s)
        Pe, Ge, PGe, PJe = run_images(m, EXT_IMG); Pv, Gv, PGv, PJv = run_images(m, VAL_IMG)
        ext_p.append(Pe); val_p.append(Pv); cuts.append(np.load(RUNS / f'{mode}_seed{s}' / 'predictions.npz')['cuts'])
        if Ge is not None:
            gate_e.append(Ge); gate_v.append(Gv); pg_v.append(PGv); pj_v.append(PJv); pg_e.append(PGe); pj_e.append(PJe)
        del m; torch.cuda.empty_cache() if DEVICE == 'cuda' else None
        print(f'{mode} seed {s}: done in {time.time() - t0:.0f}s')
    mean = lambda L: np.mean(L, 0) if L else None
    out[mode] = dict(P_ext=mean(ext_p), P_val=mean(val_p), cuts=np.mean(cuts, 0), gate_ext=mean(gate_e),
                     gate_val=mean(gate_v), PG_val=mean(pg_v), PJ_val=mean(pj_v), PG_ext=mean(pg_e), PJ_ext=mean(pj_e))
np.savez(DEST / 'external_and_gate_probs.npz', **{f'{m}_{k}': v for m, d in out.items() for k, v in d.items() if v is not None},
         y_ext=Y_EXT, y_val=Y_VAL)

# %% [markdown]
# ## 5. External results: TEIFNet vs the single-view control (paired image-level bootstrap)

# %%
rows, preds = [], {}
for mode, name in [('v2', 'TEIFNet'), ('v2_baseline', 'Single-view control')]:
    for dec in ('argmax', 'qwk_cuts'):
        p = out[mode]['P_ext'].argmax(1) if dec == 'argmax' else decode_cuts(out[mode]['P_ext'], out[mode]['cuts'])
        preds[(mode, dec)] = p; rows.append(dict(model=name, decoder=dec, **metrics(Y_EXT, p)))
ext_table = pd.DataFrame(rows); display(ext_table.round(3)) if not SMOKE else print(ext_table.round(3))
ext_table.to_csv(DEST / 'external_results.csv', index=False)

rng = np.random.default_rng(0); n = len(Y_EXT); diffs = {}
for dec in ('argmax', 'qwk_cuts'):
    a, b = preds[('v2', dec)], preds[('v2_baseline', dec)]; d = []
    for _ in range(N_BOOT):
        i = rng.integers(0, n, n); ma, mb = metrics(Y_EXT[i], a[i]), metrics(Y_EXT[i], b[i])
        d.append((ma['qwk'] - mb['qwk'], ma['kl1_recall'] - mb['kl1_recall'], ma['accuracy'] - mb['accuracy']))
    d = np.array(d); full_a, full_b = metrics(Y_EXT, a), metrics(Y_EXT, b)
    for k, key in enumerate(['qwk', 'kl1_recall', 'accuracy']):
        lo, hi = np.percentile(d[:, k], [2.5, 97.5])
        diffs[f'{dec}_{key}'] = dict(diff=round(full_a[key] - full_b[key], 4), ci=[round(lo, 4), round(hi, 4)])
        print(f'{dec:8s} {key:10s} TEIFNet - control = {full_a[key] - full_b[key]:+.4f} (95% CI {lo:+.4f} to {hi:+.4f})')
print('Image-level bootstrap (no patient IDs in the external set), %d resamples.' % N_BOOT)
print('Reference: main Swin-T ensemble on the same external set, argmax: QWK 0.668, KL1 recall 0.086, accuracy 0.385.')

# %% [markdown]
# ## 6. Gate analysis: how much does TEIFNet trust the whole-knee view, by grade?
# Gate value = average over the 256 fused features of the learned weight on the whole-knee view
# (1 = only the whole knee, 0 = only the joint zoom, 0.5 = equal).

# %%
g_val, g_ext = out['v2']['gate_val'], out['v2']['gate_ext']
gate_rows = []
for name, g, y in [('validation', g_val, Y_VAL), ('external', g_ext, Y_EXT)]:
    for k in range(N_GRADES):
        sel = y == k
        gate_rows.append(dict(set=name, true_grade=f'KL{k}', n=int(sel.sum()), gate_mean=float(g[sel].mean()),
                              gate_sd=float(g[sel].std()), share_joint_dominant=float((g[sel] < 0.5).mean())))
gate_table = pd.DataFrame(gate_rows); display(gate_table.round(3)) if not SMOKE else print(gate_table.round(3))
gate_table.to_csv(DEST / 'gate_by_grade.csv', index=False)

# which branch, on its own, finds KL1 knees? (auxiliary heads, validation fold and external set)
branch_rows = []
for set_name, y, PG, PJ, P in [('validation', Y_VAL, out['v2']['PG_val'], out['v2']['PJ_val'], out['v2']['P_val']),
                               ('external', Y_EXT, out['v2']['PG_ext'], out['v2']['PJ_ext'], out['v2']['P_ext'])]:
    for name, Pb in [('whole-knee branch alone', PG), ('joint branch alone', PJ), ('fused TEIFNet', P)]:
        branch_rows.append(dict(set=set_name, branch=name, **{k: v for k, v in metrics(y, Pb.argmax(1)).items()}))
branch_table = pd.DataFrame(branch_rows); display(branch_table.round(3)) if not SMOKE else print(branch_table.round(3))
branch_table.to_csv(DEST / 'branch_results.csv', index=False)

fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
for i, (name, g, y) in enumerate([('Validation fold', g_val, Y_VAL), ('External (Mendeley)', g_ext, Y_EXT)]):
    data_k = [g[y == k] for k in range(N_GRADES)]
    ax[i].boxplot(data_k, positions=range(N_GRADES), showfliers=False)
    ax[i].set_xticks(range(N_GRADES)); ax[i].set_xticklabels([f'KL{k}' for k in range(N_GRADES)])
    ax[i].axhline(0.5, ls=':', c='grey'); ax[i].set_title(name); ax[i].set_xlabel('True grade')
    ax[i].set_ylabel('Gate: weight on whole-knee view'); ax[i].grid(alpha=.3)
fig.suptitle('TEIFNet gate by grade (below 0.5 = relies more on the joint-space zoom)')
fig.tight_layout(); fig.savefig(DEST / 'gate_by_grade.png', dpi=200); plt.show()

# %% [markdown]
# ## 7. SUMMARY: copy everything below and send it back

# %%
summary = dict(
    external=ext_table.round(4).to_dict('records'), external_differences=diffs,
    gate_by_grade=gate_table.round(4).to_dict('records'), branches=branch_table.drop(columns='recall_per_grade').round(4).to_dict('records'),
    gate_kl1_vs_others_validation=dict(kl1=round(float(g_val[Y_VAL == 1].mean()), 4), others=round(float(g_val[Y_VAL != 1].mean()), 4)),
    n_external=int(len(Y_EXT)), n_validation=int(len(Y_VAL)), seeds=SEEDS, bootstrap=N_BOOT)
(DEST / 'summary.json').write_text(json.dumps(summary, indent=1))
print('SUMMARY'); print(json.dumps(summary, indent=1)); print('\nSaved to', DEST)
