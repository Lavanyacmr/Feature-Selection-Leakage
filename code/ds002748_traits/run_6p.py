import sys, json, numpy as np
sys.path.insert(0, '/path/to/project/analysis'); import core
D = core.load_data('/path/to/project/lap_in/fc6p', '/path/to/project/realdata/bids/participants.tsv', '/path/to/project/qc_in/qc_rows.json')
D0 = core.load_data('/path/to/project/qc_in/r', '/path/to/project/realdata/bids/participants.tsv', '/path/to/project/qc_in/qc_rows.json')
sim = np.mean([np.corrcoef(a, b)[0, 1] for a, b in zip(D['X'], D0['X'])]); print(f'mean within-subject similarity 6p vs f24 FC: {sim:.3f}')
out = {'similarity_6p_f24': float(sim)}
for t in core.PRIMARY:
    y = D['Y'][t]; idx = ~np.isnan(y); X, g, C, yy = D['X'][idx], D['group'][idx], D['cov'][idx], y[idx]
    reps = core.make_folds(g, 100, seed0=1000); K = core.RidgeKernels(X, reps)
    P, O, _ = core.ridge_cv(yy, C, K); m = core.metrics(P, O); ci = core.bootstrap_ci(P, O)
    rng = np.random.default_rng(2026); null = np.array([core.metrics(*core.ridge_cv(yy[p], C[p], K, n_rep=10)[:2])['r'] for p in (rng.permutation(len(yy)) for _ in range(1000))])
    pv = (1 + (null >= m['r']).sum()) / 1001
    out[t] = dict(n=int(idx.sum()), r=m['r'], ci=list(ci), r2=m['r2'], p_perm=float(pv), null_mean=float(null.mean()))
    print(f"{t:15s} 6p ridge r={m['r']:+.3f} [{ci[0]:+.2f},{ci[1]:+.2f}] R2cv={m['r2']:+.3f} p={pv:.3f}", flush=True)
adj = core.holm([out[t]['p_perm'] for t in core.PRIMARY])
for t, a in zip(core.PRIMARY, adj): out[t]['p_holm'] = float(a)
json.dump(out, open('/path/to/project/analysis/results_6p.json', 'w'), indent=1)
