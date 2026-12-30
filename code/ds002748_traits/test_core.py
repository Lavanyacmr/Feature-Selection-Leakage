import sys, numpy as np
sys.path.insert(0, '/path/to/project/analysis')
import core
from sklearn.linear_model import Ridge
D = core.load_data('/path/to/project/qc_in/r', '/path/to/project/realdata/bids/participants.tsv', '/path/to/project/qc_in/qc_rows.json')
X, g = D['X'], D['group']
print('X', X.shape, 'groups', g.sum(), (1-g).sum())
reps = core.make_folds(g, 1)
K = core.RidgeKernels(X, reps)
f = K.cache[0][0]; tr, te = f['tr'], f['te']
rng = np.random.default_rng(0); y = rng.normal(size=len(g))
mu, sd = X[tr].mean(0), X[tr].std(0, ddof=1)
for a in [1.0, 1e3, 1e5]:
    m = Ridge(alpha=a).fit((X[tr]-mu)/sd, y[tr]).predict((X[te]-mu)/sd)
    d = y[tr].mean() + core._dual_predict(f['s'], f['V'], f['Kte'], y[tr]-y[tr].mean(), np.array([a]))[:, 0]
    print(a, np.abs(m-d).max())
# inner fold check
a_, b_, si, Vi, Kvb = f['inner'][0]
itr, iva = tr[a_], tr[b_]
m = Ridge(alpha=10.0).fit((X[itr]-mu)/sd, y[itr]).predict((X[iva]-mu)/sd)
d = y[itr].mean() + core._dual_predict(si, Vi, Kvb, y[itr]-y[itr].mean(), np.array([10.0]))[:, 0]
print('inner', np.abs(m-d).max())
