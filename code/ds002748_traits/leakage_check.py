"""Leakage check: the full ridge pipeline on shuffled scores must give r close to 0."""
import sys, time, json, numpy as np
sys.path.insert(0, '/path/to/project/analysis')
import core
D = core.load_data('/path/to/project/qc_in/r', '/path/to/project/realdata/bids/participants.tsv', '/path/to/project/qc_in/qc_rows.json')
out = {}
for t in core.PRIMARY:
    y = D['Y'][t]; idx = ~np.isnan(y)
    X, g, C, yy = D['X'][idx], D['group'][idx], D['cov'][idx], y[idx]
    t0 = time.time()
    reps = core.make_folds(g, 10, seed0=5000)
    K = core.RidgeKernels(X, reps)
    rng = np.random.default_rng(123)
    rs = []
    for i in range(200):
        p = rng.permutation(len(yy))
        P, O, _ = core.ridge_cv(yy[p], C[p], K)
        rs.append(core.metrics(P, O)['r'])
    rs = np.array(rs)
    out[t] = dict(n=int(idx.sum()), mean_r=float(rs.mean()), sd=float(rs.std()), p95=float(np.percentile(rs, 95)))
    print(f"{t:15s} n={idx.sum()} shuffled-score r: mean {rs.mean():+.3f}, SD {rs.std():.3f}, 95th pct {np.percentile(rs,95):+.3f}  ({time.time()-t0:.0f}s)", flush=True)
json.dump(out, open('/path/to/project/analysis/leakage_check.json', 'w'), indent=1)
