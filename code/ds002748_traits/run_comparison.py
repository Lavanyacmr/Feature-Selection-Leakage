"""Observed performance of the comparison models (same outer folds as ridge)."""
import sys, json, time, numpy as np
from scipy import stats
sys.path.insert(0, '/path/to/project/analysis')
import core, cpm, models
D = core.load_data('/path/to/project/qc_in/r', '/path/to/project/realdata/bids/participants.tsv', '/path/to/project/qc_in/qc_rows.json')
prim = {r['target']: r for r in json.load(open('/path/to/project/analysis/results_primary.json'))['rq12']}
Kcorr = np.corrcoef(D['X'])
out = {}
def corrected_t(d, n_tr, n_te):
    d = np.asarray(d); J = len(d)
    v = d.var(ddof=1)
    t = d.mean() / np.sqrt((1 / J + n_te / n_tr) * v) if v > 0 else 0.0
    return float(t), float(2 * stats.t.sf(abs(t), J - 1))
for t in core.PRIMARY:
    y = D['Y'][t]; idx = ~np.isnan(y)
    X, g, C, yy = D['X'][idx], D['group'][idx], D['cov'][idx], y[idx]
    reps = core.make_folds(g, 100, seed0=1000)
    ridge_r = np.array(prim[t]['r_per_repeat'])
    n = len(yy); n_te = n / 10; n_tr = n - n_te
    res = {}
    for name, fn, nrep in [('CPM', lambda: cpm.cpm_cv(X, yy, C, reps), 100),
                           ('KRR', lambda: models.krr_cv(Kcorr[np.ix_(idx, idx)], yy, C, reps)[:2], 100),
                           ('SVR', lambda: models.svr_cv(X, yy, C, reps)[:2], 100),
                           ('RF', lambda: models.rf_cv(X, yy, C, reps, n_rep=10)[:2], 10)]:
        t0 = time.time(); P, O = fn(); m = core.metrics(P, O)
        tt, pp = corrected_t(m['r_per_repeat'] - ridge_r[:nrep], n_tr, n_te)
        res[name] = dict(r=m['r'], r_sd=m['r_sd'], r2=m['r2'], mae=m['mae'], n_rep=nrep, t_vs_ridge=tt, p_vs_ridge=pp)
        np.savez(f'/path/to/project/analysis/preds_{name}_{t}.npz', P=P, O=O)
        print(f"{t:15s} {name:4s} r={m['r']:+.3f} (SD {m['r_sd']:.3f}) R2cv={m['r2']:+.3f}  vs ridge: t={tt:+.2f} p={pp:.3f}  ({time.time()-t0:.0f}s)", flush=True)
    out[t] = res
# PLS2: all six targets jointly, complete cases
Ym = np.column_stack([D['Y'][t] for t in core.PRIMARY]); idx = ~np.isnan(Ym).any(1)
X, g, C, Yc = D['X'][idx], D['group'][idx], D['cov'][idx], Ym[idx]
reps = core.make_folds(g, 100, seed0=1000)
t0 = time.time(); P, O, ch = models.pls2_cv(X, Yc, C, reps)
for j, t in enumerate(core.PRIMARY):
    m = core.metrics(P[:, :, j], O[:, :, j])
    out[t]['PLS2'] = dict(r=m['r'], r_sd=m['r_sd'], r2=m['r2'], mae=m['mae'], n=int(idx.sum()), n_rep=100)
    print(f"{t:15s} PLS2 r={m['r']:+.3f} (SD {m['r_sd']:.3f}) R2cv={m['r2']:+.3f}  n={idx.sum()}", flush=True)
print('PLS2 components chosen (median):', np.median(ch), f'({time.time()-t0:.0f}s)')
np.savez('/path/to/project/analysis/preds_PLS2.npz', P=P, O=O)
json.dump(out, open('/path/to/project/analysis/results_comparison.json', 'w'), indent=1)
print('DONE')
