"""Primary analysis: ridge, RQ1/RQ2 (6 targets + Zung secondary) and RQ3 (traits | BDI)."""
import sys, time, json, numpy as np
sys.path.insert(0, '/path/to/project/analysis')
import core
D = core.load_data('/path/to/project/qc_in/r', '/path/to/project/realdata/bids/participants.tsv', '/path/to/project/qc_in/qc_rows.json')
N_REP, N_PERM, N_REP_PERM = 100, 1000, 10

def run(t, extra=None, label=None):
    y = D['Y'][t]; idx = ~np.isnan(y)
    C = D['cov']
    if extra is not None:
        idx &= ~np.isnan(extra); C = np.column_stack([C, extra])
    X, g, C, yy = D['X'][idx], D['group'][idx], C[idx], y[idx]
    reps = core.make_folds(g, N_REP, seed0=1000)
    K = core.RidgeKernels(X, reps)
    P, O, ch = core.ridge_cv(yy, C, K)
    m = core.metrics(P, O); ci = core.bootstrap_ci(P, O)
    rng = np.random.default_rng(2026)
    null = np.empty(N_PERM)
    for i in range(N_PERM):
        p = rng.permutation(len(yy))
        Pp, Op, _ = core.ridge_cv(yy[p], C[p], K, n_rep=N_REP_PERM)
        null[i] = core.metrics(Pp, Op)['r']
    pval = (1 + (null >= m['r']).sum()) / (N_PERM + 1)
    res = dict(target=label or t, n=int(idx.sum()), r=m['r'], r_sd=m['r_sd'], ci=list(ci), r2=m['r2'], mae=m['mae'],
               p_perm=pval, null_mean=float(null.mean()), null_p95=float(np.percentile(null, 95)),
               alpha_at_upper=float(np.mean(ch == len(core.ALPHAS) - 1)), alpha_at_lower=float(np.mean(ch == 0)),
               r_per_repeat=m['r_per_repeat'].tolist())
    np.savez(f'/path/to/project/analysis/preds_ridge_{(label or t).replace("|","_given_")}.npz', P=P, O=O, null=null)
    print(f"{res['target']:22s} n={res['n']} r={res['r']:+.3f} [{ci[0]:+.2f},{ci[1]:+.2f}] R2cv={res['r2']:+.3f} MAE={res['mae']:.2f} p={pval:.4f} "
          f"null mean {res['null_mean']:+.3f}  alpha@max {res['alpha_at_upper']:.0%}", flush=True)
    return res

t0 = time.time()
out = {'rq12': [run(t) for t in core.PRIMARY], 'secondary': [run('Zung_SDS')]}
adj = core.holm([r['p_perm'] for r in out['rq12']])
for r, a in zip(out['rq12'], adj): r['p_holm'] = float(a)
out['rq3'] = [run(t, extra=D['Y']['BDI'], label=f'{t}|BDI') for t in core.TRAITS]
adj = core.holm([r['p_perm'] for r in out['rq3']])
for r, a in zip(out['rq3'], adj): r['p_holm'] = float(a)
json.dump(out, open('/path/to/project/analysis/results_primary.json', 'w'), indent=1)
print('Holm RQ1/2:', [(r['target'], round(r['p_holm'], 4)) for r in out['rq12']])
print('Holm RQ3  :', [(r['target'], round(r['p_holm'], 4)) for r in out['rq3']])
print(f'total {time.time()-t0:.0f}s')
