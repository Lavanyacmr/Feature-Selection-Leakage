"""Download ABIDE Preprocessed ROI time series (Dosenbach 160, C-PAC, band-pass filtered, no global signal removal) and pack connectivity.
  python abide_pack.py --data C:\\Neuro\\abide --out C:\\Neuro_out_abide
Used only to test the leakage formulas on real multi-site connectivity. Files already downloaded are not downloaded again."""
import argparse, os
import numpy as np, pandas as pd
from sklearn.covariance import ledoit_wolf
def pack(series, pheno, out):
    os.makedirs(out, exist_ok=True); shapes = {}
    for x in series: shapes[np.asarray(x).shape[1]] = shapes.get(np.asarray(x).shape[1], 0) + 1
    p = max(shapes, key=shapes.get); iu = np.triu_indices(p, 1); keep, fc, lw, info = [], [], [], []
    for i, x in enumerate(series):
        x = np.asarray(x, float)
        if x.shape[1] != p or not np.isfinite(x).all(): continue
        sd = x.std(0); z = (x - x.mean(0)) / np.where(sd > 0, sd, 1); r = np.nan_to_num(z.T @ z / len(z)); C, rho = ledoit_wolf(z)
        d = np.sqrt(np.clip(np.diag(C), 1e-12, None)); C = C / np.outer(d, d)
        fc.append(np.arctanh(np.clip(r[iu], -.9999, .9999)).astype(np.float16)); lw.append(C[iu].astype(np.float16)); keep.append(i); info.append((len(x), int((sd == 0).sum()), rho))
    q = pd.DataFrame(pheno).iloc[keep].reset_index(drop=True); cols = [c for c in ("FILE_ID", "SITE_ID", "DX_GROUP", "AGE_AT_SCAN", "SEX", "func_mean_fd") if c in q]
    q = q[cols]; q[["n_volumes", "flat_rois", "shrinkage"]] = info; q.to_csv(os.path.join(out, "abide_info.csv"), index=False)
    for n, v in (("abide_fc", fc), ("abide_shrunkcorr", lw)):
        f = os.path.join(out, n + ".npz"); np.savez_compressed(f, upper=np.array(v), n_rois=p); print(f, f"{os.path.getsize(f)/1e6:.0f} MB")
    print(f"Packed {len(keep)} of {len(series)} participants, {p} columns each, {q.SITE_ID.nunique()} sites")
    print("Upload: abide_fc.npz, abide_shrunkcorr.npz and abide_info.csv from", out)
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
    from nilearn import datasets
    os.makedirs(a.data, exist_ok=True)
    b = datasets.fetch_abide_pcp(data_dir=a.data, pipeline="cpac", band_pass_filtering=True, global_signal_regression=False, derivatives=["rois_dosenbach160"], quality_checked=True)
    pack(b["rois_dosenbach160"], b["phenotypic"], a.out)
