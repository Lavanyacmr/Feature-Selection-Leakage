"""Positive controls: can the same pipeline detect signal that should be there?"""
import sys, json, numpy as np
sys.path.insert(0, '/path/to/project/analysis')
import core
D = core.load_data('/path/to/project/qc_in/r', '/path/to/project/realdata/bids/participants.tsv', '/path/to/project/qc_in/qc_rows.json')
X, g, cov = D['X'], D['group'], D['cov']
reps = core.make_folds(g, 100, seed0=1000)
K = core.RidgeKernels(X, reps)
out = {}
def report(name, y, C):
    P, O, ch = core.ridge_cv(y, C, K); m = core.metrics(P, O)
    out[name] = dict(r=m['r'], r_sd=m['r_sd'], r2=m['r2'], alpha_at_upper=float(np.mean(ch == 14)))
    print(f"{name:40s} r={m['r']:+.3f} (SD {m['r_sd']:.3f})  R2cv={m['r2']:+.3f}  alpha@max {np.mean(ch==14):.0%}", flush=True)
report('Age (covariates: sex, FD)', cov[:, 0], cov[:, 1:])
report('Mean FD (covariates: age, sex)', cov[:, 2], cov[:, :2])
report('Sex as 0/1 (covariates: age, FD)', cov[:, 1], cov[:, [0, 2]])
report('Group as 0/1 (covariates: age, sex, FD)', g.astype(float), cov)
# synthetic targets with known in-sample signal strength
rng = np.random.default_rng(11)
Z = (X - X.mean(0)) / X.std(0)
for true_r in [0.3, 0.5, 0.7]:
    rs = []
    for k in range(5):
        w = rng.normal(size=X.shape[1]); s = Z @ w; s = (s - s.mean()) / s.std()
        e = rng.normal(size=len(s)); e = (e - e.mean()) / e.std()
        y = true_r * s + np.sqrt(1 - true_r**2) * e
        P, O, _ = core.ridge_cv(y, cov, K, n_rep=20); rs.append(core.metrics(P, O)['r'])
    out[f'synthetic dense signal, r={true_r}'] = dict(r=float(np.mean(rs)))
    print(f"synthetic dense linear signal, true r={true_r}:     recovered r={np.mean(rs):+.3f}", flush=True)
json.dump(out, open('/path/to/project/analysis/positive_controls.json', 'w'), indent=1)
