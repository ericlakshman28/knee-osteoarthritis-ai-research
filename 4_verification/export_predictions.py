# Run as ONE Colab cell (same setup as your Track A notebooks: Drive mounted, Kaggle data available).
# It only re-uses saved predictions (track_a/1F_final/predictions.npz). Nothing is retrained.
import sys, numpy as np, pandas as pd
from pathlib import Path
from google.colab import drive
drive.mount('/content/drive')

OUT = Path('/content/drive/MyDrive/Knee_OA_Final_Project/research_upgrade_v2')
sys.path.insert(0, str(OUT / 'code'))
import knee_oa_common as K

data = K.load_kaggle_dataset(K.download_kaggle_root())
assert data.data_sig == K.EXPECTED_DATA_SIG, 'Data signature changed'
TEST = data.test.reset_index(drop=True)

with np.load(OUT / 'track_a' / '1F_final' / 'predictions.npz') as z:
    saved = {k: z[k] for k in z.files}
seeds = sorted({int(k.rsplit('_s', 1)[1]) for k in saved if k.startswith('test__fedavg_s')})
models = {'ensemble': saved['test__ensemble'],
          'fedavg': np.mean([saved[f'test__fedavg_s{s}'] for s in seeds], 0),
          'ra_bal': np.mean([saved[f'test__ra_bal_s{s}'] for s in seeds], 0)}
if 'test__central_ref' in saved:
    models['central_ref'] = saved['test__central_ref']

df = pd.DataFrame({'patient': pd.factorize(TEST.patient)[0] + 1, 'y_true': TEST.grade.values.astype(int)})
for name, P in models.items():
    assert len(P) == len(df)
    for g in range(5):
        df[f'{name}_p{g}'] = P[:, g]

dest = OUT / 'track_a' / 'r_check'; dest.mkdir(parents=True, exist_ok=True)
df.to_csv(dest / 'test_predictions.csv', index=False)

# Python reference values, for the comparison in R
y, pat = df.y_true.values, df.patient.values
rows = []
for name, P in models.items():
    pred = P.argmax(1); m = K.metrics(y, pred)
    for met in ['qwk', 'accuracy', 'macro_f1', 'KL1_recall', 'mae']:
        ci = K.patient_bootstrap(y, pred, pat, metric=met) if met in ('qwk', 'KL1_recall') else {'ci_low': np.nan, 'ci_high': np.nan}
        rows.append(dict(model=name, metric=met, estimate=m[met], ci_low=ci['ci_low'], ci_high=ci['ci_high']))
for met in ['KL1_recall', 'qwk']:
    d = K.paired_bootstrap(y, models['fedavg'].argmax(1), models['ra_bal'].argmax(1), pat, metric=met)
    rows.append(dict(model='ra_bal_minus_fedavg', metric=met, estimate=d['diff'], ci_low=d['ci_low'], ci_high=d['ci_high']))
ref = pd.DataFrame(rows); ref.to_csv(dest / 'python_reference.csv', index=False)
print(ref.round(4).to_string(index=False))
print('\nSaved to', dest, '-> download test_predictions.csv and python_reference.csv')
