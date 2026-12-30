"""Pack the Yale (ds007286) resting-state tables into two small files for analysis. Runs no statistics on diagnosis.
  python yale_pack.py --root C:\\Neuro\\ds007286 --out C:\\Neuro_out_yale"""
import argparse, glob, json, os, re, zipfile
import numpy as np, pandas as pd
from sklearn.covariance import ledoit_wolf
ap = argparse.ArgumentParser(); ap.add_argument("--root", required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
os.makedirs(a.out, exist_ok=True); N = 268; log = []; bad = []
def table(f):
    """Numeric table without header row or index column, whichever are present."""
    try:
        d = pd.read_csv(f, sep="\t", header=None, low_memory=False).apply(pd.to_numeric, errors="coerce")
    except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError, OSError) as e:
        bad.append(f"{os.path.relpath(f, a.root)} ({os.path.getsize(f)} bytes): {type(e).__name__}")
        return np.zeros((0, 0))
    d = d.dropna(axis=1, how="all").dropna(axis=0, how="all")
    x = d.to_numpy(float)
    if x.size == 0: bad.append(f"{os.path.relpath(f, a.root)}: no numbers"); return np.zeros((0, 0))
    if x.shape[0] > 1 and np.isnan(x[0]).mean() > .5: x = x[1:]
    if x.shape[1] == N + 1 and (np.allclose(np.diff(x[:, 0]), 1) or np.isnan(x[:, 0]).all()): x = x[:, 1:]
    if x.shape[0] == N + 1 and (np.allclose(np.diff(x[0]), 1) or np.isnan(x[0]).all()): x = x[1:]
    return x
def files(folder, kind):
    d = {}
    for f in sorted(glob.glob(os.path.join(a.root, "derivatives", folder, "sub-*", "**", f"*task-rest*_{kind}.tsv"), recursive=True)):
        d.setdefault(re.search(r"sub-[A-Za-z0-9]+", os.path.basename(f)).group(0), []).append(f)
    return d
M, T = files("MC_Shen268", "matrix"), files("roimean_Shen268", "timeseries")
subs = sorted(set(M) | set(T)); print(f"{len(subs)} participants found")
iu = np.triu_indices(N, 1); ids, fc, lw, info, shapes = [], [], [], [], {}
for i, s in enumerate(subs, 1):
    z = []
    for f in M.get(s, []):
        x = table(f); shapes[("matrix", x.shape)] = shapes.get(("matrix", x.shape), 0) + 1
        if x.shape == (N, N): z.append(x[iu])
    parts = []
    for f in T.get(s, []):
        x = table(f); x = x.T if x.shape[0] == N and x.shape[1] != N else x
        shapes[("timeseries", x.shape)] = shapes.get(("timeseries", x.shape), 0) + 1
        if x.shape[1] == N:
            sd = x.std(0); parts.append((x - x.mean(0)) / np.where(sd > 0, sd, 1))
    if not z or not parts: log.append(f"{s}: left out (matrix files {len(z)}, time-series files {len(parts)})"); continue
    X = np.nan_to_num(np.vstack(parts)); flat = int((X.std(0) == 0).sum()); C, rho = ledoit_wolf(X)
    d = np.sqrt(np.clip(np.diag(C), 1e-12, None)); C = C / np.outer(d, d)
    ids.append(s); fc.append(np.mean(z, 0).astype(np.float16)); lw.append(C[iu].astype(np.float16))
    info.append((len(z), len(parts), X.shape[0], flat, float(np.isnan(fc[-1]).mean()), rho))
    if i % 50 == 0: print(f"  {i}/{len(subs)}", flush=True)
info = pd.DataFrame(info, columns=["n_matrices", "n_runs", "n_volumes", "flat_nodes", "fraction_missing", "shrinkage"], index=ids)
for name, arr in (("yale_fc", fc), ("yale_shrunkcorr", lw)):
    p = os.path.join(a.out, name + ".npz"); np.savez_compressed(p, ids=np.array(ids), upper=np.array(arr)); print(p, f"{os.path.getsize(p)/1e6:.0f} MB")
qc = {}                                                   # head motion and scanner model from the supplied MRIQC files
for f in glob.glob(os.path.join(a.root, "derivatives", "mriqc", "**", "*task-rest*_bold.json"), recursive=True):
    try: j = json.load(open(f, encoding="utf-8"))
    except (ValueError, OSError): continue
    qc.setdefault(re.search(r"sub-[A-Za-z0-9]+", os.path.basename(f)).group(0), []).append((j.get("fd_mean"), j.get("bids_meta", {}).get("ManufacturersModelName")))
info["fd_mean"] = [np.mean([q[0] for q in qc.get(s, []) if q[0] is not None] or [np.nan]) for s in ids]
info["scanner"] = ["/".join(sorted({str(q[1]) for q in qc.get(s, []) if q[1]})) for s in ids]
print("head motion found for", int(info.fd_mean.notna().sum()), "of", len(ids))
info.to_csv(os.path.join(a.out, "yale_info.csv"))
open(os.path.join(a.out, "yale_log.txt"), "w", encoding="utf-8").write(f"packed {len(ids)} of {len(subs)}\nshapes: {shapes}\nunreadable files: {bad}\n" + "\n".join(log))
z = os.path.join(a.out, "yale_phenotype.zip")
with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as f:
    for p in glob.glob(os.path.join(a.root, "phenotype", "*")) + [os.path.join(a.root, "participants.tsv"), os.path.join(a.out, "yale_info.csv"), os.path.join(a.out, "yale_log.txt")]:
        if os.path.exists(p): f.write(p, os.path.basename(p))
print(f"Unreadable files: {bad or 'none'}")
print(f"Packed {len(ids)} participants; {len(log)} left out. Table shapes: {shapes}")
print("Upload: yale_fc.npz, yale_shrunkcorr.npz and yale_phenotype.zip from", a.out)
