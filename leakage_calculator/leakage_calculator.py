"""Leakage calculator: the AUC that choosing features on ALL participants gives when there is NO real signal.

  python leakage_calculator.py --patients 100 --controls 100 --features 12720 --alpha 0.01
  python leakage_calculator.py --patients 100 --controls 100 --alpha 0.01 --data features.csv

Without --data, features are assumed independent, which gives a higher value than correlated features.
With --data (rows = people, columns = features, numbers only; .csv or .npy) the correlation between features is used.
No diagnosis is needed. The file should hold the same number of people as the study; a larger file is subsampled.
These are expected values, not strict limits. A lower result does not prove that a study leaked. Needs: numpy.
"""
import argparse
from math import erf, sqrt
from statistics import NormalDist
import numpy as np

N = NormalDist()


def leaky_auc(n1, n0, alpha, p, eigenvalues=None, draws=4000, seed=1):
    n = n1 + n0
    z = N.inv_cdf(1 - alpha / 2)
    m = 2 * N.pdf(z) / alpha
    mu2 = (1 + 2 * z * N.pdf(z) / alpha) / n
    if mu2 >= 1:
        raise ValueError("Sample too small for this selection level.")
    base = n * (1 - mu2) / (alpha * p * m * m)
    if eigenvalues is None:
        q = np.array([1 / base])                                  # r^2 / (1 - r^2)
    else:
        lam = np.sort(np.clip(eigenvalues, 0, None))[::-1][:n - 1]
        u = np.random.default_rng(seed).standard_normal((draws, len(lam))) ** 2
        u /= u.sum(1, keepdims=True)
        inv = (u @ lam ** 2) / (u @ lam) ** 2 + base - n * (1 - mu2) / p
        q = 1 / np.maximum(inv - 1, 1e-9)
    x = np.sqrt(q) * n / sqrt(2 * n1 * n0)
    return float(np.mean([0.5 * (1 + erf(v / sqrt(2))) for v in x]))


def from_data(X, n1, n0, alpha, repeats=5, seed=1):
    X = np.asarray(X, float)
    n = n1 + n0
    if np.isnan(X).any():
        raise ValueError("The data contain missing or non-numeric values.")
    if len(X) < n:
        raise ValueError(f"The file has {len(X)} people but {n} are needed.")
    rng, out = np.random.default_rng(seed), []
    for k in range(1 if len(X) == n else repeats):
        A = X[rng.choice(len(X), n, replace=False)]
        A = A[:, A.std(0) > 0]
        A = (A - A.mean(0)) / A.std(0)
        out.append(leaky_auc(n1, n0, alpha, A.shape[1], np.linalg.eigvalsh(A @ A.T), seed=seed + k))
    return float(np.mean(out))


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--patients", type=int, required=True)
    a.add_argument("--controls", type=int, required=True)
    a.add_argument("--features", type=int)
    a.add_argument("--alpha", type=float, default=0.01)
    a.add_argument("--data")
    v = a.parse_args()
    if v.data:
        X = np.load(v.data) if v.data.endswith(".npy") else np.genfromtxt(v.data, delimiter=",")
        if X.ndim == 2 and np.isnan(X[0]).all():
            X = X[1:]                                             # header row
        print(f"Expected leaky AUC, using your data: AUC {from_data(X, v.patients, v.controls, v.alpha):.2f}")
        v.features = v.features or X.shape[1]
    if not v.features:
        a.error("give --features or --data")
    print(f"Expected leaky AUC, independent features: AUC {leaky_auc(v.patients, v.controls, v.alpha, v.features):.2f}")
