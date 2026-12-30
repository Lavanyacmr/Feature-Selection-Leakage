import sys, json, numpy as np
sys.path.insert(0, '/path/to/project/analysis')
import core
D = core.load_data('/path/to/project/qc_in/r', '/path/to/project/realdata/bids/participants.tsv', '/path/to/project/qc_in/qc_rows.json')
X, g, cov = D['X'], D['group'], D['cov']
K = core.RidgeKernels(X, core.make_folds(g, 20, seed0=1000))
Z = (X - X.mean(0)) / X.std(0)
U, S, Vt = np.linalg.svd(Z, full_matrices=False)
print('variance explained by top 5 PCs:', np.round(S[:5]**2 / (S**2).sum(), 3), ' top 20 total', round(float((S[:20]**2).sum()/(S**2).sum()), 3))
rng = np.random.default_rng(5); out = {}
for npc in [5, 20]:
    for true_r in [0.3, 0.5]:
        rs = []
        for k in range(10):
            s = U[:, :npc] @ rng.normal(size=npc); s = (s - s.mean()) / s.std()
            e = rng.normal(size=len(s)); e = (e - e.mean()) / e.std()
            y = true_r * s + np.sqrt(1 - true_r**2) * e
            P, O, _ = core.ridge_cv(y, cov, K); rs.append(core.metrics(P, O)['r'])
        out[f'top{npc}PC_r{true_r}'] = float(np.mean(rs))
        print(f'signal in top {npc:2d} PCs, true r={true_r}: recovered r={np.mean(rs):+.3f} (range {min(rs):+.2f} to {max(rs):+.2f})', flush=True)
json.dump(out, open('/path/to/project/analysis/synth_pc.json', 'w'), indent=1)
