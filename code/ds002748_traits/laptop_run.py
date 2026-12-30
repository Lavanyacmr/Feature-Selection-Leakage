"""
Overnight laptop job (resumable). Run from the folder containing this file:
    python laptop_run.py --out "C:\\Neuro_out"

Step 1: re-extract connectivity with the 6-parameter motion model (robustness check), ~10-20 s per subject.
Step 2: permutation tests for linear SVR (200 permutations x 10 repeats, as planned).
Step 3: permutation tests for random forest (100 permutations x 1 repeat; reduced because of run time).
Results are written to laptop_results.zip in the --out folder. Re-running skips finished parts.
"""
import argparse, glob, json, os, sys, time, zipfile
import numpy as np
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here)

def rebuild_f24(d):
    """confounds.txt stores values with 6 decimals, which rounds the squared motion terms to ~0;
    rebuild Friston-24 from motion_params.txt and take WM/CSF from confounds.txt."""
    p = np.loadtxt(os.path.join(d, "motion_params.txt"))
    lag = np.vstack([np.zeros((1, 6)), p[:-1]])
    wmcsf = np.loadtxt(os.path.join(d, "confounds.txt"))[:, 24:26]
    return np.column_stack([p, p ** 2, lag, lag ** 2, wmcsf])

def step1(out):
    import nibabel as nib
    from nilearn import datasets, image
    from nilearn.maskers import NiftiSpheresMasker
    dos = datasets.fetch_coords_dosenbach_2010()
    coords = np.vstack([dos.rois["x"], dos.rois["y"], dos.rois["z"]]).T
    subs = sorted(os.path.basename(p) for p in glob.glob(os.path.join(out, "sub-*")))
    # self-check: re-extracting with the original 26 confounds must reproduce the saved connectivity
    s = subs[0]; d = os.path.join(out, s); bimg = nib.load(os.path.join(d, f"{s}_space-MNI_res-3mm_bold.nii.gz"))
    brain = image.resample_to_img(datasets.load_mni152_brain_mask(resolution=2), bimg, interpolation="nearest")
    ts = NiftiSpheresMasker(seeds=coords, radius=5.0, mask_img=brain, allow_overlap=True, detrend=True,
                            standardize="zscore_sample", low_pass=0.1, high_pass=0.01, t_r=2.5).fit_transform(
        bimg, confounds=rebuild_f24(d))
    fc = np.corrcoef(ts.T); np.fill_diagonal(fc, 0); z = np.arctanh(np.clip(fc, -0.999999, 0.999999))
    iu = np.triu_indices(160, 1); chk = np.corrcoef(z[iu], np.load(os.path.join(d, f"{s}_FCz_dosenbach160.npy"))[iu])[0, 1]
    print(f"self-check on {s}: correlation with saved connectivity = {chk:.4f}", flush=True)
    if chk < 0.99:
        sys.exit("SELF-CHECK FAILED: do not continue. Check the installed packages and the input files.")
    for i, s in enumerate(subs, 1):
        d = os.path.join(out, s); dst = os.path.join(d, f"{s}_FCz_dosenbach160_6p.npy")
        if os.path.exists(dst): continue
        t0 = time.time()
        bimg = nib.load(os.path.join(d, f"{s}_space-MNI_res-3mm_bold.nii.gz"))
        conf = np.loadtxt(os.path.join(d, "confounds.txt"))[:, [0, 1, 2, 3, 4, 5, 24, 25]]
        brain = image.resample_to_img(datasets.load_mni152_brain_mask(resolution=2), bimg, interpolation="nearest")
        masker = NiftiSpheresMasker(seeds=coords, radius=5.0, mask_img=brain, allow_overlap=True, detrend=True,
                                    standardize="zscore_sample", low_pass=0.1, high_pass=0.01, t_r=2.5)
        ts = masker.fit_transform(bimg, confounds=conf)
        with np.errstate(invalid="ignore", divide="ignore"): fc = np.corrcoef(ts.T)
        fc = np.nan_to_num(fc); np.fill_diagonal(fc, 0)
        np.save(dst, np.arctanh(np.clip(fc, -0.999999, 0.999999)))
        print(f"[6p {i}/{len(subs)}] {s} done in {time.time()-t0:.0f}s", flush=True)

def perms(out, model, n_perm, n_rep_perm, res_path):
    import core, models
    D = core.load_data(out, os.path.join(here, "participants.tsv"), os.path.join(here, "qc_rows.json"))
    obs = json.load(open(os.path.join(here, "results_comparison.json")))
    res = json.load(open(res_path)) if os.path.exists(res_path) else {}
    for t in core.PRIMARY:
        if t in res: continue
        y = D["Y"][t]; idx = ~np.isnan(y)
        X, g, C, yy = D["X"][idx], D["group"][idx], D["cov"][idx], y[idx]
        reps = core.make_folds(g, 100, seed0=1000)
        rng = np.random.default_rng(2026); null = []; t0 = time.time()
        for k in range(n_perm):
            p = rng.permutation(len(yy))
            if model == "SVR": P, O, _ = models.svr_cv(X, yy[p], C[p], reps, n_rep=n_rep_perm)
            else: P, O, _ = models.rf_cv(X, yy[p], C[p], reps, n_rep=n_rep_perm, n_jobs=-1)
            null.append(core.metrics(P, O)["r"])
            if (k + 1) % 20 == 0: print(f"  {model} {t}: {k+1}/{n_perm} permutations ({time.time()-t0:.0f}s)", flush=True)
        null = np.array(null); o = obs[t][model]["r"]
        res[t] = dict(r=o, p_perm=float((1 + (null >= o).sum()) / (n_perm + 1)), null_mean=float(null.mean()),
                      n_perm=n_perm, n_rep_perm=n_rep_perm)
        json.dump(res, open(res_path, "w"), indent=1)
        print(f"{model} {t}: r={o:+.3f} p={res[t]['p_perm']:.3f} (null mean {null.mean():+.3f})", flush=True)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args()
    print("Step 1/3: 6-parameter connectivity", flush=True); step1(a.out)
    print("Step 2/3: SVR permutations", flush=True); perms(a.out, "SVR", 200, 10, os.path.join(a.out, "perm_SVR.json"))
    print("Step 3/3: random forest permutations", flush=True); perms(a.out, "RF", 100, 1, os.path.join(a.out, "perm_RF.json"))
    zp = os.path.join(a.out, "laptop_results.zip")
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
        for f in glob.glob(os.path.join(a.out, "sub-*", "*_6p.npy")) + [os.path.join(a.out, "perm_SVR.json"), os.path.join(a.out, "perm_RF.json")]:
            z.write(f, os.path.relpath(f, a.out))
    print(f"ALL DONE. Results saved to: {zp}")
