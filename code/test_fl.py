import sys, math, tempfile
from pathlib import Path
import numpy as np, pandas as pd, torch
from PIL import Image
sys.path.insert(0, sys.argv[1])
import knee_oa_common as K
ok = []
def check(n, c):
    assert c, n; ok.append(n)

# ---- 1. aggregation identical to Notebook 05's original ----
FL_MOMENTUM = 0.9
def orig_aggregate(method, g_state, states, sizes, steps, param_names):
    N = sum(sizes); p = [s / N for s in sizes]; new = {}
    if method == 'fednova':
        rho = FL_MOMENTUM
        a = [(t - rho * (1 - rho ** t) / (1 - rho)) / (1 - rho) for t in steps]
        tau_eff = sum(pi * ai for pi, ai in zip(p, a))
    for k, gv in g_state.items():
        if not torch.is_floating_point(gv): new[k] = gv.clone(); continue
        if method == 'fednova' and k in param_names:
            d = sum(pi * (gv - s[k]) / ai for pi, ai, s in zip(p, a, states)); new[k] = gv - tau_eff * d
        else:
            new[k] = gv + sum(pi * 1.0 * (s[k] - gv) for pi, s in zip(p, states))
    return new

g = torch.Generator().manual_seed(0)
gs = {'w': torch.randn(4, 3, generator=g), 'b': torch.randn(3, generator=g), 'n': torch.tensor(5)}
sts = [{'w': gs['w'] + torch.randn(4, 3, generator=g) * .1, 'b': gs['b'] + .1 * i, 'n': torch.tensor(7)} for i in range(4)]
sizes, steps = [100, 40, 80, 60], [7, 3, 5, 4]
for m in ['fedavg', 'fednova']:
    a = K.fl_aggregate(m, gs, sts, sizes, steps, {'w', 'b'}, 0.9)
    b = orig_aggregate(m, gs, sts, sizes, steps, {'w', 'b'})
    check(f'{m} aggregation = NB05', all(torch.allclose(a[k].float(), b[k].float()) for k in gs))
w = K.ra_weights(sizes, [1.0, 2.0, 1.5, 0.8], beta=0.5)
a = K.fl_aggregate('ra_bal', gs, sts, sizes, steps, {'w', 'b'}, 0.9, weights=w)
manual = gs['w'] + sum(float(wi) * (s['w'] - gs['w']) for wi, s in zip(w, sts))
check('RA weighted average', torch.allclose(a['w'], manual) and torch.equal(a['n'], gs['n']))

# ---- 2. tiny real FL run on CPU, interrupted and resumed ----
rng = np.random.default_rng(0)
with tempfile.TemporaryDirectory() as td:
    td = Path(td); rows, images = [], {}
    for i in range(60):
        rel = f'img{i}.png'; images[rel] = rng.integers(0, 255, (224, 224), dtype=np.uint8)
        rows.append(dict(rel=rel, patient=f'p{i // 2}', grade=int(rng.integers(0, 5))))
    fr = pd.DataFrame(rows)
    cl_raw = {'A': fr.iloc[:24].reset_index(drop=True), 'B': fr.iloc[24:48].reset_index(drop=True)}
    val = fr.iloc[48:].reset_index(drop=True)
    clients = {}
    for n, c in cl_raw.items():
        tr, lv = K.local_validation_split(c, 0.25, 0)
        clients[n] = dict(train=tr, local_val=lv)
    cfg = K.Config(NUM_WORKERS=0, FL_BATCH=8)
    K.seed_all(1); m0 = K.build_model('swin_t', pretrained=False)
    init = {k: v.detach().clone() for k, v in m0.state_dict().items()}; del m0
    crit = K.fl_criterion(fr, cfg)
    for method in ['ra_bal', 'fedprox', 'fednova']:
        p = td / f'{method}.pt'
        st1 = K.fl_run(method, clients, images, val, cfg, 1, 1, init, 'swin_t', crit, path=p, log=None)
        check(f'{method} round 1 saved', st1['round'] == 1 and p.exists())
        st2 = K.fl_run(method, clients, images, val, cfg, 1, 2, init, 'swin_t', crit, path=p, log=None)
        check(f'{method} resumed to round 2', st2['round'] == 2 and len(st2['history']) == 2)
        h = st2['history'][-1]
        check(f'{method} weights sum to 1', abs(sum(h['weights'].values()) - 1) < 1e-6)
        check(f'{method} best state + val probs', st2['best_state'] is not None and st2['best_val_probs'].shape == (12, 5))
        if method == 'ra_bal':
            check('ra_bal records a score per client', len(h['scores']) == 2)
    # same seed => same result for a deterministic method rerun from scratch
    sa = K.fl_run('fedavg', clients, images, val, cfg, 1, 1, init, 'swin_t', crit, log=None)
    sb = K.fl_run('fedavg', clients, images, val, cfg, 1, 1, init, 'swin_t', crit, log=None)
    k0 = 'head.weight'
    check('fedavg reproducible for same seed', torch.allclose(sa['global_state'][k0], sb['global_state'][k0], atol=1e-5))
    sc = K.fl_run('fedavg', clients, images, val, cfg, 2, 1, init, 'swin_t', crit, log=None)
    check('different seed => different data order', not torch.allclose(sa['global_state'][k0], sc['global_state'][k0]))

print(f'ALL {len(ok)} FL CHECKS PASSED'); [print('  ok -', o) for o in ok]
