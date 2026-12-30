"""
Leakage-safe prediction of questionnaire scores from resting-state FC.

Every data-dependent step (covariate regression, feature standardisation, edge selection,
hyperparameter tuning) is fitted on the training fold only and applied unchanged to the test fold.
Inner tuning folds reuse the outer-training standardisation (no test information enters).
"""
import csv
import json
import os

import numpy as np
from scipy import stats
from sklearn.model_selection import StratifiedKFold

ALPHAS = np.logspace(-2, 5, 15)
EXCLUDED = {"sub-22", "sub-49", "sub-64"}  # mean FD > 0.2 mm (pre-specified rule 1)
PRIMARY = ["BDI", "RRS-brooding", "RRS-reflection", "TAS-26", "ECR-anx", "ECR-avoid"]
TRAITS = PRIMARY[1:]


def _num(v):
    return np.nan if v in ("n/a", "", "NA") else float(v)


def load_data(deriv_dir, participants_tsv, qc_json):
    """Return dict with subject ids, FC edge matrix X, table of scores and covariates."""
    P = list(csv.DictReader(open(participants_tsv), delimiter="\t"))
    qc = {r["sub"]: r for r in json.load(open(qc_json))}
    P = [p for p in P if p["participant_id"] not in EXCLUDED]
    subs = [p["participant_id"] for p in P]
    iu = np.triu_indices(160, 1)
    X = np.stack([np.load(os.path.join(deriv_dir, s, f"{s}_FCz_dosenbach160.npy"))[iu] for s in subs])
    cols = PRIMARY + ["Zung_SDS"]
    Y = {c: np.array([_num(p[c]) for p in P]) for c in cols}
    cov = np.column_stack([
        np.array([float(p["age"]) for p in P]),
        np.array([1.0 if p["gender"] == "f" else 0.0 for p in P]),
        np.array([qc[s]["meanfd"] for s in subs]),
    ])
    group = np.array([1 if p["group"] == "depr" else 0 for p in P])
    return dict(subs=subs, X=X, Y=Y, cov=cov, group=group)


def make_folds(group, n_repeats, seed0=1000, k=10, k_inner=5):
    """Outer stratified 10-fold splits per repeat, each with inner stratified 5-fold splits."""
    reps = []
    for r in range(n_repeats):
        outer = StratifiedKFold(k, shuffle=True, random_state=seed0 + r)
        folds = []
        for tr, te in outer.split(np.zeros(len(group)), group):
            inner = StratifiedKFold(k_inner, shuffle=True, random_state=seed0 + 100000 + r)
            inn = [(tr[a], tr[b]) for a, b in inner.split(np.zeros(len(tr)), group[tr])]
            folds.append((tr, te, inn))
        reps.append(folds)
    return reps


# ---------------------------------------------------------------- covariates
def residualise(y, C, tr, te):
    """Fit OLS of y on [1, C] in the training fold; return residuals for train and test."""
    A = np.column_stack([np.ones(len(y)), C])
    b, *_ = np.linalg.lstsq(A[tr], y[tr], rcond=None)
    return y[tr] - A[tr] @ b, y[te] - A[te] @ b


# ---------------------------------------------------------------- ridge (dual form)
class RidgeKernels:
    """Precomputes, for every outer fold, the linear kernel of training-standardised features
    and the eigendecompositions needed for inner tuning. These depend only on X and the folds,
    so permutations of y reuse them."""

    def __init__(self, X, reps):
        self.cache = []
        for folds in reps:
            fc = []
            for tr, te, inn in folds:
                mu = X[tr].mean(0)
                sd = X[tr].std(0, ddof=1)
                sd[sd == 0] = 1.0
                Z = (X - mu) / sd
                K = Z @ Z[tr].T  # all subjects x training subjects
                Ktr = K[tr]
                s, V = np.linalg.eigh(Ktr)
                inner = []
                for itr, iva in inn:
                    a = np.searchsorted(tr, itr)
                    b = np.searchsorted(tr, iva)
                    # centre the kernel on the inner-training subjects, so the inner fit equals
                    # ridge with an intercept fitted on the inner-training data
                    Kaa, Kba = Ktr[np.ix_(a, a)], Ktr[np.ix_(b, a)]
                    cm = Kaa.mean(0)
                    gm = cm.mean()
                    Kaa = Kaa - cm[None, :] - cm[:, None] + gm
                    Kba = Kba - cm[None, :] - Kba.mean(1)[:, None] + gm
                    si, Vi = np.linalg.eigh(Kaa)
                    inner.append((a, b, si, Vi, Kba))
                fc.append(dict(tr=tr, te=te, Kte=K[te], s=s, V=V, inner=inner))
            self.cache.append(fc)


def _dual_predict(s, V, Kq, yc, alphas):
    """Predictions (n_query x n_alpha) of centred kernel ridge for several penalties."""
    proj = V.T @ yc
    coef = V @ (proj[:, None] / (s[:, None] + alphas[None, :]))
    return Kq @ coef


def ridge_cv(y, C, kern, alphas=ALPHAS, n_rep=None):
    """Run repeated CV. Returns per-repeat predictions (n_rep x n) and residualised observed y,
    plus chosen alpha indices."""
    reps = kern.cache[:n_rep] if n_rep else kern.cache
    n = len(y)
    P = np.full((len(reps), n), np.nan)
    O = np.full((len(reps), n), np.nan)
    chosen = []
    for r, folds in enumerate(reps):
        for f in folds:
            tr, te = f["tr"], f["te"]
            ytr, yte = residualise(y, C, tr, te)
            err = np.zeros(len(alphas))
            for a, b, si, Vi, Kvb in f["inner"]:
                m = ytr[a].mean()
                pr = m + _dual_predict(si, Vi, Kvb, ytr[a] - m, alphas)
                err += ((pr - ytr[b][:, None]) ** 2).sum(0)
            j = int(np.argmin(err))
            chosen.append(j)
            m = ytr.mean()
            P[r, te] = m + _dual_predict(f["s"], f["V"], f["Kte"], ytr - m, alphas[[j]])[:, 0]
            O[r, te] = yte
    return P, O, np.array(chosen)


# ---------------------------------------------------------------- metrics
def metrics(P, O):
    """Mean over repeats of Pearson r, cross-validated R2 (baseline = training mean of
    residualised y, which is 0) and MAE."""
    rs = np.array([stats.pearsonr(p, o)[0] for p, o in zip(P, O)])
    r2 = np.array([1 - ((o - p) ** 2).sum() / (o ** 2).sum() for p, o in zip(P, O)])
    mae = np.array([np.abs(o - p).mean() for p, o in zip(P, O)])
    return dict(r=rs.mean(), r_sd=rs.std(ddof=1), r2=r2.mean(), mae=mae.mean(), r_per_repeat=rs)


def bootstrap_ci(P, O, n_boot=2000, seed=7):
    p = P.mean(0)
    o = O.mean(0)
    rng = np.random.default_rng(seed)
    n = len(p)
    bs = []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        if np.std(p[i]) > 0 and np.std(o[i]) > 0:
            bs.append(np.corrcoef(p[i], o[i])[0, 1])
    return np.percentile(bs, [2.5, 97.5])


def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    m = len(p)
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj
