"""Connectome-based predictive modelling (Shen et al., 2017), leak-free and leaky variants."""
import numpy as np
from scipy import stats
import core

def _edge_r(Xtr, ytr):
    Xc = Xtr - Xtr.mean(0); yc = ytr - ytr.mean()
    den = np.sqrt((Xc**2).sum(0) * (yc**2).sum()); den[den == 0] = np.inf
    return (Xc.T @ yc) / den

def _rcrit(n, p=0.01):
    t = stats.t.ppf(1 - p / 2, n - 2)
    return t / np.sqrt(n - 2 + t**2)

def cpm_cv(X, y, C, reps, leaky=False, n_rep=None):
    """leaky=False: covariates and edge selection fitted in each training fold.
    leaky=True : covariates regressed and edges selected once on ALL participants (a common error),
                 then the same 10-fold CV is run on the selected-edge strength."""
    reps = reps[:n_rep] if n_rep else reps
    n = len(y)
    if leaky:
        A = np.column_stack([np.ones(n), C]); b, *_ = np.linalg.lstsq(A, y, rcond=None)
        yres = y - A @ b
        r = _edge_r(X, yres); rc = _rcrit(n)
        strength_all = X[:, r > rc].sum(1) - X[:, r < -rc].sum(1)
    P = np.full((len(reps), n), np.nan); O = np.full((len(reps), n), np.nan)
    for i, folds in enumerate(reps):
        for tr, te, _ in folds:
            if leaky:
                ytr, yte = yres[tr], yres[te]; s = strength_all
            else:
                ytr, yte = core.residualise(y, C, tr, te)
                r = _edge_r(X[tr], ytr); rc = _rcrit(len(tr))
                s = X[:, r > rc].sum(1) - X[:, r < -rc].sum(1)
            if np.std(s[tr]) == 0:
                P[i, te] = ytr.mean()
            else:
                k, c = np.polyfit(s[tr], ytr, 1); P[i, te] = k * s[te] + c
            O[i, te] = yte
    return P, O
