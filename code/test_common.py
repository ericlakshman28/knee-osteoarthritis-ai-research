"""Tests for knee_oa_common.py: new code must match the original notebook code and known answers."""
import sys, hashlib, re, tempfile, warnings
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score, balanced_accuracy_score, recall_score

sys.path.insert(0, sys.argv[1])
import knee_oa_common as K

warnings.filterwarnings('ignore')
rng = np.random.default_rng(0)
ok = []


def check(name, cond):
    assert cond, name
    ok.append(name)


# ---------- synthetic OOF-like data ----------
n = 3000
y = rng.choice(5, n, p=[.4, .18, .26, .13, .03])
logits = rng.normal(0, 1, (n, 5)) + 2.2 * np.eye(5)[y] + 0.8 * np.eye(5)[np.clip(y + rng.choice([-1, 1], n), 0, 4)]
P = np.exp(logits); P /= P.sum(1, keepdims=True)
folds = rng.integers(0, 5, n)
patients = np.repeat(np.arange(n // 2), 2)

# 1. metrics equal sklearn
pred = P.argmax(1)
m = K.metrics(y, pred)
check('accuracy', np.isclose(m['accuracy'], accuracy_score(y, pred)))
check('qwk', np.isclose(m['qwk'], cohen_kappa_score(y, pred, weights='quadratic')))
check('macro_f1', np.isclose(m['macro_f1'], f1_score(y, pred, average='macro', labels=range(5), zero_division=0)))
check('balanced_acc', np.isclose(m['balanced_accuracy'], balanced_accuracy_score(y, pred)))
check('KL1_recall', np.isclose(m['KL1_recall'], recall_score(y, pred, labels=[1], average=None)[0]))
check('mae', np.isclose(m['mae'], np.abs(y - pred).mean()))


# 2. tune_cuts(accuracy) identical to Notebook 02's original
def orig_tune_cuts(P, y, passes=3):
    cuts = np.array([.5, 1.5, 2.5, 3.5]); ev = P @ np.arange(5)
    for _ in range(passes):
        for i in range(4):
            lo = cuts[i - 1] + .05 if i > 0 else -.5
            hi = cuts[i + 1] - .05 if i < 3 else 4.5
            best, best_c = -1, cuts[i]
            for c in np.linspace(lo, hi, 61):
                t = cuts.copy(); t[i] = c
                a = (np.digitize(ev, t) == y).mean()
                if a > best: best, best_c = a, c
            cuts[i] = best_c
    return cuts


def orig_nested(P, y, folds):
    correct = 0
    for k in np.unique(folds):
        c = orig_tune_cuts(P[folds != k], y[folds != k]); mk = folds == k
        correct += (np.digitize(P[mk] @ np.arange(5), c) == y[mk]).sum()
    return correct / len(y)


check('tune_cuts reproduces NB02', np.allclose(K.tune_cuts(P, y, 'accuracy'), orig_tune_cuts(P, y)))
pred_n, _ = K.nested_decode('cuts_accuracy', P, y, folds)
check('nested cuts reproduces NB02', np.isclose((pred_n == y).mean(), orig_nested(P, y, folds)))

# 3. every decoder runs nested and returns valid grades; qwk-tuned cuts beat accuracy cuts on QWK in-sample
for d in K.DECODERS:
    p_d, prm = K.nested_decode(d, P, y, folds)
    check(f'decoder {d} valid', p_d.min() >= 0 and p_d.max() <= 4 and len(p_d) == n and len(prm) == 5)
c_acc, c_q = K.tune_cuts(P, y, 'accuracy'), K.tune_cuts(P, y, 'qwk')
check('qwk cuts >= acc cuts on qwk', K.qwk(y, K.decode_cuts(P, c_q)) >= K.qwk(y, K.decode_cuts(P, c_acc)) - 1e-12)
check('prior tau=0 is argmax', np.array_equal(K.prior_adjusted(P, np.full(5, .2), 0.0), P.argmax(1)))

# 4. ordinal conformal: contiguous, contains mode, coverage on calibrated data
Pc = rng.dirichlet(np.ones(5) * 0.7, 6000)
yc = np.array([rng.choice(5, p=p) for p in Pc])     # labels drawn from P -> exchangeable
q = K.fit_ordinal_conformal(Pc[:3000], yc[:3000], alpha=0.1)
S = K.ordinal_sets(Pc[3000:], q)
rows_contig = all(np.all(np.diff(np.where(r)[0]) == 1) for r in S)
check('ordinal sets contiguous', rows_contig)
check('ordinal sets contain mode', S[np.arange(3000), Pc[3000:].argmax(1)].all())
cov = S[np.arange(3000), yc[3000:]].mean()
check(f'marginal coverage ~0.90 (got {cov:.3f})', 0.88 <= cov <= 0.93)
qm = K.fit_ordinal_conformal(Pc[:3000], yc[:3000], alpha=0.1, mondrian=True)
Sm = K.ordinal_sets(Pc[3000:], qm)
rep = K.set_report(Sm, yc[3000:])
check('mondrian per-grade coverage >= 0.87', (rep.loc[rep.grade != 'all', 'coverage'] >= 0.87).all())
check('readable sets', K.readable_sets(S[:3])[0].startswith('KL'))
# APS score of the mode equals its own probability
Sc = K.ordinal_aps_scores(Pc[:5])
check('score of mode = p(mode)', np.allclose(Sc[np.arange(5), Pc[:5].argmax(1)], Pc[:5].max(1)))
check('score of last grade = 1', np.allclose(Sc.max(1), 1.0))

# 5. bootstrap
b0 = K.paired_bootstrap(y, pred, pred, patients, 'qwk', n_boot=300)
check('paired identical -> 0', abs(b0['diff']) < 1e-12 and abs(b0['ci_low']) < 1e-12)
worse = pred.copy(); flip = rng.random(n) < 0.15; worse[flip] = rng.integers(0, 5, flip.sum())
b1 = K.paired_bootstrap(y, worse, pred, patients, 'qwk', n_boot=500)
check('paired better -> positive, small p', b1['diff'] > 0 and b1['ci_low'] > 0 and b1['p_boot'] < 0.01)
pb = K.patient_bootstrap(y, pred, patients, 'accuracy', n_boot=300)
check('bootstrap point = metric', np.isclose(pb['estimate'], m['accuracy']) and pb['ci_low'] < pb['estimate'] < pb['ci_high'])
check('non_inferior', K.non_inferior(-0.01, 0.02) and not K.non_inferior(-0.03, 0.02))

# 6. Holm (known answer)
check('holm', np.allclose(K.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06]))

# 7. RA-FL weights reproduce Notebook 10 / 16 round-2 values
w = K.ra_weights([1896, 648, 1624, 1610], [1.45380, 1.55115, 1.44934, 1.30734], beta=0.5)
check(f'ra_weights reproduce NB16 ({np.round(w, 5)})', np.allclose(w, [0.32282, 0.10509, 0.27713, 0.29496], atol=2e-5))
check('ra beta0 = fedavg', np.allclose(K.ra_weights([20, 80], [0.1, 3.0], beta=0), [0.2, 0.8]))
# grade-balanced NLL: a client with only easy KL0 cases is NOT rewarded once KL1 is poor
Pe = np.tile([.9, .025, .025, .025, .025], (100, 1)); ye = np.zeros(100, int)
ye2 = np.r_[np.zeros(90, int), np.ones(10, int)]
check('balanced nll penalises poor minority grade', K.grade_balanced_nll(Pe, ye2) > 3 * K.grade_balanced_nll(Pe, ye))

# 8. Dirichlet clients identical to Notebook 05's original
fr = pd.DataFrame(dict(patient=np.repeat([f'9{i:06d}' for i in range(800)], 2), grade=rng.choice(5, 1600, p=[.4, .18, .26, .13, .03])))
fr['rel'] = [f'x{i}.png' for i in range(1600)]


def orig_make_clients(frame, n, alpha, seed):
    r = np.random.default_rng(seed)
    subj = frame.groupby('patient').grade.max().reset_index(); assign = {}
    for g in sorted(subj.grade.unique()):
        ids = subj.loc[subj.grade == g, 'patient'].to_numpy().copy(); r.shuffle(ids)
        props = r.dirichlet(np.repeat(alpha, n)); cuts = (np.cumsum(props)[:-1] * len(ids)).astype(int)
        for c, grp in enumerate(np.split(ids, cuts)):
            for pid in grp: assign[pid] = f'Hospital_{chr(65 + c)}'
    part = frame.assign(client=frame.patient.map(assign))
    return {nm: part[part.client == nm].reset_index(drop=True) for nm in [f'Hospital_{chr(65 + c)}' for c in range(n)]}


a = K.make_clients_dirichlet(fr, 4, 0.5, 42); b = orig_make_clients(fr, 4, 0.5, 42)
check('dirichlet clients reproduce NB05', all(a[k].rel.tolist() == b[k].rel.tolist() for k in b))
tr, va = K.local_validation_split(a['Hospital_A'], 0.15, 42)
check('local val patient-disjoint', not (set(tr.patient) & set(va.patient)) and 0.08 < len(va) / len(a['Hospital_A']) < 0.25)
sites = {p: 'ABCD'[i % 4] for i, p in enumerate(fr.patient.unique())}
sc = K.make_clients_by_site(fr, sites)
check('site clients cover all, patient-safe', sum(len(v) for v in sc.values()) == len(fr) and len(sc) == 4)
nz = K.adjacent_label_noise(fr, 0.3, 1)
check('noise only +-1', np.abs(nz.grade.values - fr.grade.values).max() <= 1 and 0.2 < (nz.grade != fr.grade).mean() < 0.32)

# 9. Dataset loader: DATA_SIG identical to Notebook 01's formula on a fake dataset tree
from PIL import Image
with tempfile.TemporaryDirectory() as td:
    root = Path(td)
    for split, pid0 in [('train', 9000000), ('val', 9100000), ('test', 9200000)]:
        for g in range(5):
            d = root / split / str(g); d.mkdir(parents=True)
            for j in range(2):
                arr = rng.integers(0, 255, (224, 224), dtype=np.uint8)
                Image.fromarray(arr).save(d / f'{pid0 + g * 10 + j}{"LR"[j]}.png')
    data = K.load_kaggle_dataset(root)
    rows = []
    for split in ['train', 'val', 'test']:
        for g in range(5):
            for p in sorted((root / split / str(g)).glob('*.png')):
                rows.append(dict(rel=str(p.relative_to(root)), split=split, grade=g))
    sig = hashlib.sha256(pd.DataFrame(rows)[['rel', 'grade', 'split']].to_csv(index=False).encode()).hexdigest()[:16]
    check('DATA_SIG formula unchanged', data.data_sig == sig and len(data.frame) == 30)
    # fold manifest round-trip
    dev = data.dev.copy(); dev['fold'] = np.arange(len(dev)) % 5
    dev[['rel', 'patient', 'grade', 'fold']].to_csv(root / 'folds.csv', index=False)
    dv = K.load_folds(root, data.dev, 5, data.test)
    check('load_folds', (dv.fold.values == dev.fold.values).all())

    # 10. torch: models build, train 1 epoch on CPU, predict, checkpoint + sidecar
    import torch
    for arch in ['convnext_tiny', 'efficientnet_v2_s', 'swin_t', 'densenet121', 'vit_b_16']:
        mdl = K.build_model(arch, pretrained=False).eval()
        with torch.no_grad():
            out = mdl(torch.zeros(1, 3, 224, 224))
        check(f'{arch} -> 5 logits', tuple(out.shape) == (1, 5) and K.head_of(mdl, arch).out_features == 5)
    cfg = K.Config(EPOCHS=1, BATCH=8, NUM_WORKERS=0)
    mdl = K.train_model('densenet121', 2e-4, data.train, data.images, cfg, seed=1, tag='t', pretrained=False,
                        deterministic=True, log=None)
    Pt = K.predict_probs(mdl, data.test, data.images, num_workers=0)
    check('predict_probs rows sum to 1', Pt.shape == (10, 5) and np.allclose(Pt.sum(1), 1, atol=1e-4))
    K.save_checkpoint(mdl, root / 'fold0.pt', dict(arch='densenet121', fold=0, seed=1))
    check('checkpoint sidecar', (root / 'fold0.json').exists())
    st = torch.load(root / 'fold0.pt', map_location='cpu', weights_only=True)
    m2 = K.build_model('densenet121', False); m2.load_state_dict(st, strict=True)
    check('checkpoint reloads strictly (weights_only)', True)

print(f'ALL {len(ok)} CHECKS PASSED')
for o in ok: print('  ok -', o)
