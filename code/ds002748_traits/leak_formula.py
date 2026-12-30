"""Validate the analytical leakage-inflation formula for whole-sample edge selection (CPM)."""
import sys, json, numpy as np
from scipy import stats
sys.path.insert(0, '.'); import core, cpm
def r_formula(n, p, a):
    z = stats.norm.ppf(1 - a / 2); ph = stats.norm.pdf(z)
    mu2 = (1 + 2 * z * ph / a) / n
    return (1 + a * n * (1 - mu2) / (4 * p * ph ** 2)) ** -0.5
def leaky_insample(X, y, a):
    n = len(y); r = cpm._edge_r(X, y); rc = cpm._rcrit(n, a)
    s = X[:, r > rc].sum(1) - X[:, r < -rc].sum(1); return np.corrcoef(s, y)[0, 1]
rng = np.random.default_rng(3); out = {'sim': []}
for n in [30, 62, 100, 200, 500]:
    for p in [1000, 12720]:
        sims = [leaky_insample(rng.normal(size=(n, p)), rng.normal(size=n), 0.01) for _ in range(20)]
        out['sim'].append(dict(n=n, p=p, formula=float(r_formula(n, p, 0.01)), sim_mean=float(np.mean(sims)), sim_sd=float(np.std(sims))))
        print(f"n={n:4d} p={p:6d}  formula {r_formula(n,p,0.01):.3f}  simulated {np.mean(sims):.3f} (SD {np.std(sims):.3f})", flush=True)
D = core.load_data('/path/to/project/qc_in/r', '/path/to/project/realdata/bids/participants.tsv', '/path/to/project/qc_in/qc_rows.json')
y = D['Y']['BDI']; idx = ~np.isnan(y); X = D['X'][idx]; Xs = (X - X.mean(0)) / X.std(0)
real = [leaky_insample(Xs, rng.permutation(y[idx]), 0.01) for _ in range(50)]
out['real'] = dict(n=int(idx.sum()), p=12720, formula=float(r_formula(idx.sum(), 12720, 0.01)), real_shuffled_insample=float(np.mean(real)), leaky_cv_shuffled=0.957)
print('real FC, shuffled BDI: formula %.3f, in-sample %.3f, leaky CV (earlier) 0.957' % (r_formula(idx.sum(), 12720, 0.01), np.mean(real)))
for n in [62, 200, 1000, 5000]: print('formula curve n=%d: %.3f' % (n, r_formula(n, 12720, 0.01)))
json.dump(out, open('leak_formula.json', 'w'), indent=1)
