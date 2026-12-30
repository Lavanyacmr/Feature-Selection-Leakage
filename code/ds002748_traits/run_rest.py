"""Permutations for fast comparison models, corrected model tests, robustness and exploratory analyses."""
import sys, json, time, numpy as np
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from nilearn import datasets
sys.path.insert(0, '/path/to/project/analysis')
import core, cpm, models
D = core.load_data('/path/to/project/qc_in/r', '/path/to/project/realdata/bids/participants.tsv', '/path/to/project/qc_in/qc_rows.json')
Kcorr = np.corrcoef(D['X']); out = {}
def log(*a): print(*a, flush=True)
def sub(t, extra_mask=None):
    y = D['Y'][t]; idx = ~np.isnan(y)
    if extra_mask is not None: idx &= extra_mask
    return idx, D['X'][idx], D['group'][idx], D['cov'][idx], y[idx]
def perm_p(obs, fn, n_perm, n, seed=2026):
    rng = np.random.default_rng(seed); null = np.empty(n_perm)
    for i in range(n_perm): null[i] = fn(rng.permutation(n))
    return float((1 + (null >= obs).sum()) / (n_perm + 1)), float(null.mean())

# 1. permutation tests (200) for CPM, KRR and PLS2 -------------------------------------------
comp = json.load(open('/path/to/project/analysis/results_comparison.json'))
for t in core.PRIMARY:
    idx, X, g, C, y = sub(t); reps = core.make_folds(g, 100, seed0=1000)
    p, nm = perm_p(comp[t]['CPM']['r'], lambda pp: core.metrics(*cpm.cpm_cv(X, y[pp], C[pp], reps, n_rep=10))['r'], 200, len(y))
    comp[t]['CPM'].update(p_perm=p, null_mean=nm)
    Kc = Kcorr[np.ix_(idx, idx)]
    p2, nm2 = perm_p(comp[t]['KRR']['r'], lambda pp: core.metrics(*models.krr_cv(Kc, y[pp], C[pp], reps, n_rep=10)[:2])['r'], 200, len(y))
    comp[t]['KRR'].update(p_perm=p2, null_mean=nm2)
    log(f'{t:15s} CPM p={p:.3f} (null mean {nm:+.3f})  KRR p={p2:.3f} (null mean {nm2:+.3f})')
Ym = np.column_stack([D['Y'][t] for t in core.PRIMARY]); cidx = ~np.isnan(Ym).any(1)
X, g, C, Yc = D['X'][cidx], D['group'][cidx], D['cov'][cidx], Ym[cidx]; reps = core.make_folds(g, 100, seed0=1000)
rng = np.random.default_rng(2026); nullP = np.empty((200, 6))
for i in range(200):
    pp = rng.permutation(len(Yc)); P, O, _ = models.pls2_cv(X, Yc[pp], C[pp], reps, n_rep=10)
    nullP[i] = [core.metrics(P[:, :, j], O[:, :, j])['r'] for j in range(6)]
for j, t in enumerate(core.PRIMARY):
    comp[t]['PLS2'].update(p_perm=float((1 + (nullP[:, j] >= comp[t]['PLS2']['r']).sum()) / 201), null_mean=float(nullP[:, j].mean()))
    log(f'{t:15s} PLS2 p={comp[t]["PLS2"]["p_perm"]:.3f} (null mean {nullP[:, j].mean():+.3f})')

# 2. corrected repeated k-fold t-test on per-fold MSE (Nadeau & Bengio 2003; Bouckaert & Frank 2004) --
def fold_mse(P, O, reps):
    return np.array([np.mean((P[i, te] - O[i, te]) ** 2) for i, folds in enumerate(reps) for tr, te, _ in folds])
for t in core.PRIMARY:
    idx, X, g, C, y = sub(t); reps = core.make_folds(g, 100, seed0=1000)
    R = np.load(f'/path/to/project/analysis/preds_ridge_{t}.npz'); base = fold_mse(R['P'], R['O'], reps)
    n = len(y); frac = (n / 10) / (n - n / 10)
    for name in ['CPM', 'KRR', 'SVR', 'RF']:
        Q = np.load(f'/path/to/project/analysis/preds_{name}_{t}.npz'); nrep = Q['P'].shape[0]
        d = fold_mse(Q['P'], Q['O'], reps[:nrep]) - base[:nrep * 10]
        tt = d.mean() / np.sqrt((1 / len(d) + frac) * d.var(ddof=1))
        comp[t][name].update(t_mse_vs_ridge=float(tt), p_mse_vs_ridge=float(2 * stats.t.sf(abs(tt), len(d) - 1)))
        for k in ['t_vs_ridge', 'p_vs_ridge']: comp[t][name].pop(k, None)
    log(t, {k: round(v['p_mse_vs_ridge'], 3) for k, v in comp[t].items() if 'p_mse_vs_ridge' in v})
json.dump(comp, open('/path/to/project/analysis/results_comparison.json', 'w'), indent=1)

# 3. robustness: network-level features, patients only ---------------------------------------
nets = np.array(datasets.fetch_coords_dosenbach_2010().networks); names = sorted(set(nets))
iu = np.triu_indices(160, 1); A = np.zeros((160, 160)); A[iu] = 1
Fz = np.zeros((len(D['subs']), 160, 160)); Fz[:, iu[0], iu[1]] = D['X']; Fz = Fz + Fz.transpose(0, 2, 1)
feats = []
for a in range(len(names)):
    for b in range(a, len(names)):
        ia, ib = np.where(nets == names[a])[0], np.where(nets == names[b])[0]
        blk = Fz[:, ia][:, :, ib]
        feats.append(blk[:, np.triu_indices(len(ia), 1)[0], np.triu_indices(len(ia), 1)[1]].mean(1) if a == b else blk.mean((1, 2)))
Xnet = np.column_stack(feats); log('network features', Xnet.shape)
def ridge_full(X, g, C, y, n_perm=1000):
    reps = core.make_folds(g, 100, seed0=1000); K = core.RidgeKernels(X, reps)
    P, O, _ = core.ridge_cv(y, C, K); m = core.metrics(P, O)
    p, nm = perm_p(m['r'], lambda pp: core.metrics(*core.ridge_cv(y[pp], C[pp], K, n_rep=10)[:2])['r'], n_perm, len(y))
    return dict(r=m['r'], r2=m['r2'], ci=list(core.bootstrap_ci(P, O)), p_perm=p, null_mean=nm, n=int(len(y)))
out['network_level'] = {}; out['patients_only'] = {}
for t in core.PRIMARY:
    idx, X, g, C, y = sub(t)
    out['network_level'][t] = ridge_full(Xnet[idx], g, C, y)
    idp, Xp, gp, Cp, yp = sub(t, D['group'] == 1)
    out['patients_only'][t] = ridge_full(Xp, gp, Cp, yp)
    log(f"{t:15s} network-level r={out['network_level'][t]['r']:+.3f} p={out['network_level'][t]['p_perm']:.3f} | patients only (n={len(yp)}) r={out['patients_only'][t]['r']:+.3f} p={out['patients_only'][t]['p_perm']:.3f}")

# 4. head-motion check -----------------------------------------------------------------------
out['motion'] = {}
for t in core.PRIMARY:
    idx, X, g, C, y = sub(t); fd = C[:, 2]
    rr, pr = stats.pearsonr(fd, y)
    reps = core.make_folds(g, 100, seed0=1000); P = np.full((100, len(y)), np.nan)
    for i, folds in enumerate(reps):
        for tr, te, _ in folds:
            k, c = np.polyfit(fd[tr], y[tr], 1); P[i, te] = k * fd[te] + c
    rcv = np.mean([stats.pearsonr(P[i], y)[0] for i in range(100)])
    out['motion'][t] = dict(r_fd_target=float(rr), p=float(pr), cv_r_fd_only=float(rcv))
    log(f'{t:15s} FD-target r={rr:+.3f} (p={pr:.3f}); FD-only CV r={rcv:+.3f}')

# 5. learning curves --------------------------------------------------------------------------
out['learning_curve'] = {}
for t in core.PRIMARY:
    idx, X, g, C, y = sub(t); rng = np.random.default_rng(31); lc = {}
    for m in [20, 30, 40, 50]:
        rs = []
        for d in range(100):
            tr = np.sort(rng.choice(len(y), m, replace=False)); te = np.setdiff1d(np.arange(len(y)), tr)
            inner = StratifiedKFold(5, shuffle=True, random_state=d)
            try: inn = [(tr[a], tr[b]) for a, b in inner.split(np.zeros(m), g[tr])]
            except ValueError: inn = [(tr[a], tr[b]) for a, b in StratifiedKFold(5, shuffle=True, random_state=d).split(np.zeros(m), np.zeros(m))]
            K = core.RidgeKernels(X, [[(tr, te, inn)]]); P, O, _ = core.ridge_cv(y, C, K)
            rs.append(stats.pearsonr(P[0, te], O[0, te])[0])
        lc[m] = dict(mean=float(np.mean(rs)), sd=float(np.std(rs)))
    out['learning_curve'][t] = lc
    log(t, 'learning curve', {m: round(v['mean'], 3) for m, v in lc.items()})

# 6. diagnostic baseline: F32 patients vs controls, L2 logistic regression in kernel coordinates --
P_ = [p for p in __import__('csv').DictReader(open('/path/to/project/realdata/bids/participants.tsv'), delimiter='\t') if p['participant_id'] not in core.EXCLUDED]
icd = np.array([p['ICD-10'] for p in P_]); keep = (D['group'] == 0) | np.isin(icd, ['F32.0', 'F32.1'])
X, g, C = D['X'][keep], D['group'][keep], D['cov'][keep]; reps = core.make_folds(g, 100, seed0=1000)
CS = np.logspace(-4, 2, 7)
def logit_cv(lab, n_rep=None):
    rr = reps[:n_rep] if n_rep else reps; S = np.full((len(rr), len(lab)), np.nan)
    for i, folds in enumerate(rr):
        for tr, te, inn in folds:
            mu = X[tr].mean(0); sd = X[tr].std(0, ddof=1); sd[sd == 0] = 1; Z = (X - mu) / sd
            def coords(a_idx, q_idx):
                K = Z[a_idx] @ Z[a_idx].T; s, V = np.linalg.eigh(K); keepv = s > 1e-8 * s.max()
                Vk, sk = V[:, keepv], s[keepv]
                return Vk * np.sqrt(sk), (Z[q_idx] @ Z[a_idx].T) @ Vk / np.sqrt(sk)
            ll = np.zeros(len(CS))
            for itr, iva in inn:
                A_, B_ = coords(itr, iva)
                for k, c in enumerate(CS):
                    pr = LogisticRegression(C=c, max_iter=2000).fit(A_, lab[itr]).predict_proba(B_)[:, 1]
                    ll[k] -= np.sum(lab[iva] * np.log(pr + 1e-12) + (1 - lab[iva]) * np.log(1 - pr + 1e-12))
            A_, B_ = coords(tr, te)
            S[i, te] = LogisticRegression(C=CS[np.argmin(ll)], max_iter=2000).fit(A_, lab[tr]).predict_proba(B_)[:, 1]
    return np.mean([roc_auc_score(lab, s) for s in S])
t0 = time.time(); auc = logit_cv(g); log(f'diagnostic AUC (F32 vs control, n={len(g)}): {auc:.3f} ({time.time()-t0:.0f}s)')
rng = np.random.default_rng(2026); null = np.array([logit_cv(g[rng.permutation(len(g))], n_rep=10) for _ in range(200)])
out['diagnostic'] = dict(n=int(len(g)), n_patients=int(g.sum()), auc=float(auc), p_perm=float((1 + (null >= auc).sum()) / 201), null_mean=float(null.mean()))
log('diagnostic', out['diagnostic'])
json.dump(out, open('/path/to/project/analysis/results_robustness.json', 'w'), indent=1)
log('DONE')
