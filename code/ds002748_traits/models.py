"""Comparison models, all leak-free: KRR (correlation kernel), linear SVR, PLS2 (kernel form), RF."""
import numpy as np
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor
import core

SVR_C = np.logspace(-4, 1, 10)

def _centre(Ktr, Kte):
    cm = Ktr.mean(0); g = cm.mean()
    return Ktr - cm[None] - cm[:, None] + g, Kte - cm[None] - Kte.mean(1)[:, None] + g

# ---------------------------------------------------------------- generic kernel ridge (fixed kernel)
def krr_cv(Kfull, y, C, reps, alphas=core.ALPHAS, n_rep=None):
    reps = reps[:n_rep] if n_rep else reps
    n = len(y); P = np.full((len(reps), n), np.nan); O = P.copy(); ch = []
    for i, folds in enumerate(reps):
        for tr, te, inn in folds:
            ytr, yte = core.residualise(y, C, tr, te)
            err = np.zeros(len(alphas))
            for itr, iva in inn:
                a = np.searchsorted(tr, itr); b = np.searchsorted(tr, iva)
                Ka, Kb = _centre(Kfull[np.ix_(itr, itr)], Kfull[np.ix_(iva, itr)])
                s, V = np.linalg.eigh(Ka); m = ytr[a].mean()
                err += ((m + core._dual_predict(s, V, Kb, ytr[a] - m, alphas) - ytr[b][:, None]) ** 2).sum(0)
            j = int(np.argmin(err)); ch.append(j)
            Ka, Kb = _centre(Kfull[np.ix_(tr, tr)], Kfull[np.ix_(te, tr)])
            s, V = np.linalg.eigh(Ka); m = ytr.mean()
            P[i, te] = m + core._dual_predict(s, V, Kb, ytr - m, alphas[[j]])[:, 0]; O[i, te] = yte
    return P, O, np.array(ch)

# ---------------------------------------------------------------- linear SVR on training-standardised features
def svr_cv(X, y, C, reps, n_rep=None, Cs=SVR_C):
    reps = reps[:n_rep] if n_rep else reps
    n = len(y); P = np.full((len(reps), n), np.nan); O = P.copy(); ch = []
    for i, folds in enumerate(reps):
        for tr, te, inn in folds:
            ytr, yte = core.residualise(y, C, tr, te)
            sd_y = ytr.std(ddof=1); m_y = ytr.mean()
            mu = X[tr].mean(0); sd = X[tr].std(0, ddof=1); sd[sd == 0] = 1
            Z = (X - mu) / sd; K = Z @ Z[tr].T
            err = np.zeros(len(Cs))
            for itr, iva in inn:
                a = np.searchsorted(tr, itr); b = np.searchsorted(tr, iva)
                ys = (ytr[a] - ytr[a].mean()) / ytr[a].std(ddof=1)
                for k, c in enumerate(Cs):
                    pr = SVR(kernel='precomputed', C=c, epsilon=0.1).fit(K[tr][np.ix_(a, a)], ys).predict(K[tr][np.ix_(b, a)])
                    pr = pr * ytr[a].std(ddof=1) + ytr[a].mean()
                    err[k] += ((pr - ytr[b]) ** 2).sum()
            j = int(np.argmin(err)); ch.append(j)
            m = SVR(kernel='precomputed', C=Cs[j], epsilon=0.1).fit(K[tr], (ytr - m_y) / sd_y)
            P[i, te] = m.predict(K[te]) * sd_y + m_y; O[i, te] = yte
    return P, O, np.array(ch)

# ---------------------------------------------------------------- PLS2 in kernel form (equals NIPALS PLS2 on standardised X, Y)
def _kpls(K, Y, ncomp, tol=1e-12, max_iter=500):
    """Kernel PLS (Rosipal & Trejo, 2001). K: centred training kernel; Y: standardised targets.
    Returns T, U (n x ncomp)."""
    n = K.shape[0]; Kd = K.copy(); Yd = Y.copy(); T = np.zeros((n, ncomp)); U = np.zeros((n, ncomp))
    for a in range(ncomp):
        u = Yd[:, np.argmax((Yd ** 2).sum(0))].copy()
        for _ in range(max_iter):
            t = Kd @ u; t /= np.linalg.norm(t)
            c = Yd.T @ t; u_new = Yd @ c; u_new /= np.linalg.norm(u_new)
            if np.linalg.norm(u_new - u) < tol: u = u_new; break
            u = u_new
        t = Kd @ u; t /= np.linalg.norm(t)
        T[:, a] = t; U[:, a] = u
        D = np.eye(n) - np.outer(t, t)
        Kd = D @ Kd @ D; Yd = Yd - np.outer(t, t @ Yd)
    return T, U

def kpls_predict(Ktr, Kte, Y, ncomps):
    """Predictions of standardised Y for each number of components in ncomps (list)."""
    T, U = _kpls(Ktr, Y, max(ncomps))
    out = {}
    for k in ncomps:
        Tk, Uk = T[:, :k], U[:, :k]
        B = Uk @ np.linalg.solve(Tk.T @ Ktr @ Uk, Tk.T @ Y)
        out[k] = Kte @ B
    return out

def pls2_cv(X, Ymat, C, reps, ncomp_max=10, n_rep=None):
    """Ymat: n x q targets (complete cases). Covariates regressed per target inside training folds."""
    reps = reps[:n_rep] if n_rep else reps
    n, q = Ymat.shape; P = np.full((len(reps), n, q), np.nan); O = P.copy(); ch = []
    ks = list(range(1, ncomp_max + 1))
    for i, folds in enumerate(reps):
        for tr, te, inn in folds:
            R = [core.residualise(Ymat[:, j], C, tr, te) for j in range(q)]
            Ytr = np.column_stack([r[0] for r in R]); Yte = np.column_stack([r[1] for r in R])
            mu = X[tr].mean(0); sd = X[tr].std(0, ddof=1); sd[sd == 0] = 1
            Z = (X - mu) / sd; K = Z @ Z[tr].T
            err = np.zeros(len(ks))
            for itr, iva in inn:
                a = np.searchsorted(tr, itr); b = np.searchsorted(tr, iva)
                Ka, Kb = _centre(K[tr][np.ix_(a, a)], K[tr][np.ix_(b, a)])
                ym, ys = Ytr[a].mean(0), Ytr[a].std(0, ddof=1)
                pr = kpls_predict(Ka, Kb, (Ytr[a] - ym) / ys, ks)
                for kk, k in enumerate(ks):
                    err[kk] += ((((pr[k] * ys + ym) - Ytr[b]) / ys) ** 2).sum()
            j = ks[int(np.argmin(err))]; ch.append(j)
            Ka, Kb = _centre(K[tr], K[te])
            ym, ys = Ytr.mean(0), Ytr.std(0, ddof=1)
            P[i, te] = kpls_predict(Ka, Kb, (Ytr - ym) / ys, [j])[j] * ys + ym; O[i, te] = Yte
    return P, O, np.array(ch)

# ---------------------------------------------------------------- random forest (min leaf tuned by out-of-bag error)
def rf_cv(X, y, C, reps, n_rep=None, leaves=(1, 5, 10), n_trees=500, seed=0, n_jobs=2):
    reps = reps[:n_rep] if n_rep else reps
    n = len(y); P = np.full((len(reps), n), np.nan); O = P.copy(); ch = []
    for i, folds in enumerate(reps):
        for tr, te, _ in folds:
            ytr, yte = core.residualise(y, C, tr, te)
            best, bm = np.inf, None
            for L in leaves:
                m = RandomForestRegressor(n_trees, max_features='sqrt', min_samples_leaf=L, oob_score=True,
                                          n_jobs=n_jobs, random_state=seed).fit(X[tr], ytr)
                e = ((m.oob_prediction_ - ytr) ** 2).mean()
                if e < best: best, bm, bl = e, m, L
            ch.append(bl); P[i, te] = bm.predict(X[te]); O[i, te] = yte
    return P, O, np.array(ch)
