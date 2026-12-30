#!/usr/bin/env python3
"""
Resting-state fMRI preprocessing and ROI extraction for one BIDS subject.

Steps
  1. Load T1w and BOLD (BIDS layout) and read TR / SliceTiming from the JSON sidecars.
  2. Discard the first N volumes (default 10).
  3. Slice-timing correction (FFT phase shift to the middle acquisition time), if SliceTiming is available.
  4. Motion correction (ANTs rigid, to the mean volume); 6 motion parameters and Power framewise displacement.
  5. T1w -> MNI152 (ANTs SyN) and mean BOLD -> T1w (ANTs affine, mutual information).
  6. BOLD -> MNI (2 x 2 x 2 resampled to 3 mm) in one interpolation step.
  7. Nuisance regression (Friston-24, white matter, CSF), linear detrending and band-pass filtering
     (0.01-0.1 Hz), done inside ROI extraction.
  8. ROI time series for the Dosenbach-160 atlas (5 mm spheres) and the Fisher-z connectivity matrix.
  9. QC: registration overlay images, motion summary and step timings.

Usage
  python preprocess_v2.py --bids C:\\Neuro\\ds005917 --sub sub-MOA101 --out C:\\Neuro_out_v6_ds005917 --ses ses-b0

Changes from preprocess.py (22 Dec 2026). The processing steps and settings are the same.
  * Reads BIDS folders with sessions (--ses) and uses only the resting-state run (longest run if there are several).
  * If the chosen session has no T1w image, uses the first T1w from another session and records this in report.json.
  * Also saves the raw (uncleaned) ROI time series and full-precision confounds, so that ablations need no rerun.
  * --skull whole (22 Dec, after a failed alignment check): the T1w is first aligned to a whole-head template and its skull is
    removed; the brain is then aligned to the MNI brain template, as for ds002748, whose T1w images came without a skull.
    The mean BOLD is brain-masked and aligned to the T1w brain with a rigid (6-parameter) transform.
  * Checks that cleaning the raw ROI series again gives the same connectivity.

Notes
  * White-matter and CSF signals use MNI-space masks (nilearn template-based WM mask; CSF approximated as
    brain mask minus grey and white matter, eroded). This is simpler than native-space segmentation.
  * This pipeline is not DPARSF. Report its steps as they are, if the outputs are used in a paper.
"""
import argparse
import glob
import json
import os
import time

import numpy as np
import nibabel as nib


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ----------------------------------------------------------------------------------------------
# BIDS helpers
# ----------------------------------------------------------------------------------------------
def find_one(pattern):
    hits = sorted(glob.glob(pattern))
    if not hits:
        raise FileNotFoundError(f"No file matches {pattern}")
    return hits[0]


def find_files(bids, sub, ses):
    """Resting-state BOLD (longest run) and T1w image for one subject. Returns paths and notes."""
    notes = []
    roots = [os.path.join(bids, sub, ses)] if ses else [os.path.join(bids, sub)]
    bolds = sorted(glob.glob(os.path.join(roots[0], "func", "*task-rest*_bold.nii*")))
    if not bolds:
        raise FileNotFoundError(f"No resting-state BOLD for {sub} in {roots[0]}")
    if len(bolds) > 1:
        lens = [nib.load(b).shape[3] for b in bolds]
        notes.append(f"{len(bolds)} rest runs with {lens} volumes; longest used")
        bolds = [bolds[int(np.argmax(lens))]]
    t1s = sorted(glob.glob(os.path.join(roots[0], "anat", "*_T1w.nii*")))
    if not t1s and ses:
        t1s = sorted(glob.glob(os.path.join(bids, sub, "ses-*", "anat", "*_T1w.nii*")))
        if t1s:
            notes.append("no T1w in chosen session; used " + os.path.basename(t1s[0]))
    if not t1s:
        raise FileNotFoundError(f"No T1w image for {sub}")
    return t1s[0], bolds[0], notes


def read_bold_meta(bids, sub, bold_path):
    """Merge top-level task JSON with the subject sidecar (sidecar wins), BIDS inheritance style."""
    meta = {}
    for p in sorted(glob.glob(os.path.join(bids, "task-rest*_bold.json"))):
        meta.update(json.load(open(p, encoding="utf-8")))
    side = bold_path.replace(".nii.gz", ".json").replace(".nii", ".json")
    if os.path.exists(side):
        meta.update(json.load(open(side, encoding="utf-8")))
    return meta


# ----------------------------------------------------------------------------------------------
# Slice timing
# ----------------------------------------------------------------------------------------------
def slice_time_correct(data, slice_times, tr):
    """Shift each slice's time series to the middle acquisition time using an FFT phase shift.

    data: (x, y, z, t). slice_times: seconds, length z.
    """
    slice_times = np.asarray(slice_times, float)
    ref = (slice_times.min() + slice_times.max()) / 2.0
    nt = data.shape[3]
    # mirror-pad in time to reduce wrap-around
    padded = np.concatenate([data[..., ::-1], data, data[..., ::-1]], axis=3)
    n = padded.shape[3]
    freqs = np.fft.rfftfreq(n, d=1.0)  # cycles per volume
    out = np.empty_like(data, dtype=np.float32)
    for z in range(data.shape[2]):
        # Slice z is sampled at n*TR + slice_times[z]. The value at the reference time n*TR + ref is
        # x_z(n + d) with d = (ref - slice_times[z]) / TR volumes; a shift by +d multiplies the
        # spectrum by exp(+2*pi*i*f*d).
        d = (ref - slice_times[z]) / tr
        spec = np.fft.rfft(padded[:, :, z, :], axis=-1)
        spec *= np.exp(2j * np.pi * freqs * d)
        shifted = np.fft.irfft(spec, n=n, axis=-1)
        out[:, :, z, :] = shifted[..., nt:2 * nt]
    return out


# ----------------------------------------------------------------------------------------------
# Motion parameters
# ----------------------------------------------------------------------------------------------
def rigid_params_from_transform(tx_path, ants):
    """Return (rx, ry, rz [rad], tx, ty, tz [mm]) from an ANTs rigid/affine transform file."""
    tx = ants.read_transform(tx_path)
    p = np.asarray(tx.parameters, float)
    m = p[:9].reshape(3, 3)
    t = p[9:12]
    # Euler angles (x-y-z convention) from the rotation part
    ry = np.arcsin(np.clip(-m[2, 0], -1, 1))
    rx = np.arctan2(m[2, 1], m[2, 2])
    rz = np.arctan2(m[1, 0], m[0, 0])
    return np.array([rx, ry, rz, *t])


def power_fd(params, radius=50.0):
    d = np.vstack([np.zeros((1, 6)), np.diff(params, axis=0)])
    return np.abs(d[:, 3:]).sum(1) + radius * np.abs(d[:, :3]).sum(1)


def friston24(params):
    p = params
    p_lag = np.vstack([np.zeros((1, 6)), p[:-1]])
    return np.hstack([p, p ** 2, p_lag, p_lag ** 2])


# ----------------------------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bids", required=True)
    ap.add_argument("--sub", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ses", default="", help="session folder, e.g. ses-b0; leave empty if there are no sessions")
    ap.add_argument("--skull", choices=["whole", "stripped"], default="whole",
                    help="whole: T1w still contains the skull; stripped: skull already removed (ds002748)")
    ap.add_argument("--delete-bold", action="store_true", help="delete the large MNI-space BOLD file at the end")
    ap.add_argument("--dummy", type=int, default=10, help="volumes to discard at the start")
    ap.add_argument("--radius", type=float, default=5.0,
                    help="ROI sphere radius in mm (5 = original Dosenbach 10-mm-diameter spheres; larger radii overlap)")
    ap.add_argument("--confounds", choices=["f24", "6p"], default="f24",
                    help="f24: Friston-24 + WM + CSF (as in DPARSF/REST-meta-MDD); 6p: 6 motion + WM + CSF")
    ap.add_argument("--fd-threshold", type=float, default=0.2, help="reported only; exclusion is decided later")
    args = ap.parse_args()

    import ants
    from nilearn import datasets, image, masking, plotting
    from nilearn.maskers import NiftiSpheresMasker
    from scipy import ndimage

    timings = {}
    t0 = time.time()
    outdir = os.path.join(args.out, args.sub)
    os.makedirs(outdir, exist_ok=True)

    # 1. Load -----------------------------------------------------------------------------------
    t1_path, bold_path, notes = find_files(args.bids, args.sub, args.ses)
    for n in notes:
        log("NOTE: " + n)
    meta = read_bold_meta(args.bids, args.sub, bold_path)
    bold_img = nib.load(bold_path)
    tr = float(meta.get("RepetitionTime", bold_img.header.get_zooms()[3]))
    nvol = bold_img.shape[3]
    log(f"{args.sub}: BOLD {bold_img.shape}, TR={tr}s, T1w {nib.load(t1_path).shape}")
    report = {"subject": args.sub, "bold_shape": list(bold_img.shape), "TR": tr, "n_volumes_raw": nvol,
              "dummy_removed": args.dummy, "session": args.ses, "notes": notes,
              "bold_file": os.path.basename(bold_path), "t1_file": os.path.basename(t1_path)}

    # 2. Discard dummy volumes -----------------------------------------------------------------
    data = np.asarray(bold_img.dataobj, dtype=np.float32)[..., args.dummy:]

    # 3. Slice timing ----------------------------------------------------------------------------
    st = meta.get("SliceTiming")
    ts = time.time()
    if st is not None and len(st) == data.shape[2]:
        data = slice_time_correct(data, st, tr)
        report["slice_timing"] = "applied (FFT shift to middle acquisition time)"
    else:
        report["slice_timing"] = "SKIPPED: SliceTiming missing or does not match slice count"
        log("WARNING: slice-timing correction skipped (no matching SliceTiming)")
    timings["slice_timing_s"] = round(time.time() - ts, 1)

    # 4. Motion correction -----------------------------------------------------------------------
    ts = time.time()
    # write to disk and read with ANTs so orientation is preserved
    tmp4d = os.path.join(outdir, "_tmp_bold.nii.gz")
    nib.save(nib.Nifti1Image(data, bold_img.affine, bold_img.header), tmp4d)
    bold_ants = ants.image_read(tmp4d)
    mean_ants = ants.get_average_of_timeseries(bold_ants)
    mc = ants.motion_correction(bold_ants, fixed=mean_ants, type_of_transform="BOLDRigid")
    params = np.array([rigid_params_from_transform(v[0], ants) for v in mc["motion_parameters"]])
    fd = power_fd(params)
    np.savetxt(os.path.join(outdir, "motion_params.txt"), params, fmt="%.6f",
               header="rx ry rz (rad) tx ty tz (mm)")
    np.savetxt(os.path.join(outdir, "fd_power.txt"), fd, fmt="%.6f")
    report.update({"mean_fd_power_mm": round(float(fd.mean()), 4),
                   "max_fd_power_mm": round(float(fd.max()), 4),
                   "n_vols_fd_above_threshold": int((fd > args.fd_threshold).sum()),
                   "max_abs_translation_mm": round(float(np.abs(params[:, 3:]).max()), 3),
                   "max_abs_rotation_deg": round(float(np.degrees(np.abs(params[:, :3])).max()), 3)})
    mc_img = mc["motion_corrected"]
    mean_mc = ants.get_average_of_timeseries(mc_img)
    timings["motion_correction_s"] = round(time.time() - ts, 1)
    log(f"motion correction done: mean FD={fd.mean():.3f} mm")

    # 5. Registration -------------------------------------------------------------------------------
    ts = time.time()
    tpl_nii = datasets.load_mni152_template(resolution=2)
    tpl_path = os.path.join(outdir, "_tpl.nii.gz")
    nib.save(tpl_nii, tpl_path)
    tpl = ants.image_read(tpl_path)
    t1 = ants.image_read(t1_path)
    t1 = ants.n4_bias_field_correction(t1)
    if args.skull == "whole":
        tdir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "templates")
        head = ants.image_read(os.path.join(tdir, "MNI152_T1_2mm_head.nii.gz"))
        head_mask = ants.image_read(os.path.join(tdir, "MNI152_T1_2mm_brain_mask.nii.gz"))
        reg_head = ants.registration(fixed=head, moving=t1, type_of_transform="SyN")
        t1_mask = ants.apply_transforms(fixed=t1, moving=head_mask, transformlist=reg_head["invtransforms"],
                                        interpolator="linear")
        t1_mask = ants.threshold_image(t1_mask, 0.5, 2)
        t1_brain = t1 * t1_mask
        report["t1_brain_ml"] = round(float(t1_mask.sum() * np.prod(t1.spacing) / 1000), 0)
        log(f"skull removed: brain volume {report['t1_brain_ml']:.0f} ml")
    else:
        t1_mask, t1_brain = ants.threshold_image(t1, 1e-6, 1e12), t1
    report["skull"] = args.skull
    reg_t1 = ants.registration(fixed=tpl, moving=t1_brain, type_of_transform="SyN")
    timings["t1_to_mni_s"] = round(time.time() - ts, 1)
    ts = time.time()
    if args.skull == "whole":
        mean_n4 = ants.n4_bias_field_correction(mean_mc)
        bold_mask = ants.get_mask(mean_n4)
        reg_bold = ants.registration(fixed=t1_brain, moving=mean_n4 * bold_mask, type_of_transform="Rigid",
                                     aff_metric="mattes")
        wm_ = ants.apply_transforms(fixed=t1, moving=bold_mask, transformlist=reg_bold["fwdtransforms"],
                                    interpolator="nearestNeighbor")
        report["bold_brain_ml"] = round(float(bold_mask.sum() * np.prod(bold_mask.spacing) / 1000), 0)
        report["bold_t1_overlap_dice"] = round(float(2 * (wm_ * t1_mask).sum() / (wm_.sum() + t1_mask.sum())), 3)
        log(f"BOLD to T1w: brain overlap {report['bold_t1_overlap_dice']:.2f} (expected above about 0.85)")
    else:
        reg_bold = ants.registration(fixed=t1, moving=mean_mc, type_of_transform="Affine", aff_metric="mattes")
    timings["bold_to_t1_s"] = round(time.time() - ts, 1)

    # 6. BOLD -> MNI 3 mm, single interpolation ------------------------------------------------------
    ts = time.time()
    tpl3 = ants.resample_image(tpl, (3, 3, 3), use_voxels=False, interp_type=0)
    tx_list = reg_t1["fwdtransforms"] + reg_bold["fwdtransforms"]
    bold_mni = ants.apply_transforms(fixed=tpl3, moving=mc_img, transformlist=tx_list,
                                     imagetype=3, interpolator="linear")
    bold_mni_path = os.path.join(outdir, f"{args.sub}_space-MNI_res-3mm_bold.nii.gz")
    ants.image_write(bold_mni, bold_mni_path)
    # BOLD affine/header: set TR in the 4th zoom for nilearn
    bimg = nib.load(bold_mni_path)
    hdr = bimg.header.copy(); z = list(hdr.get_zooms()); z[3] = tr; hdr.set_zooms(z)
    bimg = nib.Nifti1Image(np.asarray(bimg.dataobj, dtype=np.float32), bimg.affine, hdr)
    nib.save(bimg, bold_mni_path)
    t1_mni = ants.apply_transforms(fixed=tpl, moving=t1, transformlist=reg_t1["fwdtransforms"])
    t1_mni_path = os.path.join(outdir, f"{args.sub}_space-MNI_T1w.nii.gz")
    ants.image_write(t1_mni, t1_mni_path)
    meanb_mni = ants.apply_transforms(fixed=tpl, moving=mean_mc, transformlist=tx_list)
    meanb_mni_path = os.path.join(outdir, f"{args.sub}_space-MNI_meanbold.nii.gz")
    ants.image_write(meanb_mni, meanb_mni_path)
    timings["warp_bold_s"] = round(time.time() - ts, 1)

    # 7. Nuisance signals ------------------------------------------------------------------------------
    ts = time.time()
    brain = image.resample_to_img(datasets.load_mni152_brain_mask(resolution=2), bimg, interpolation="nearest")
    gm = image.resample_to_img(datasets.load_mni152_gm_mask(resolution=2), bimg, interpolation="nearest")
    wm = image.resample_to_img(datasets.load_mni152_wm_mask(resolution=2), bimg, interpolation="nearest")
    b, g, w = (np.asarray(x.dataobj) > 0 for x in (brain, gm, wm))
    wm_er = ndimage.binary_erosion(w, iterations=2)
    # CSF: darkest 5% of template intensities inside an eroded brain mask (mainly the ventricles)
    tpl3_nii = image.resample_to_img(tpl_nii, bimg, interpolation="continuous")
    tv = np.asarray(tpl3_nii.dataobj)
    b_er = ndimage.binary_erosion(b, iterations=3)
    csf = b_er & ~w & (tv < np.percentile(tv[b_er], 5))
    bd = np.asarray(bimg.dataobj)
    # BOLD coverage: voxels with signal in the mean image
    covered = bd.mean(3) > 0.1 * np.percentile(bd.mean(3)[b], 90)
    wm_sig = bd[wm_er].mean(0) if wm_er.sum() > 10 else np.zeros(bd.shape[3])
    csf_sig = bd[csf].mean(0) if csf.sum() > 10 else np.zeros(bd.shape[3])
    motion_regs = friston24(params) if args.confounds == "f24" else params
    confounds = np.column_stack([motion_regs, wm_sig, csf_sig])
    report["confound_model"] = args.confounds + " + WM + CSF"
    report["roi_radius_mm"] = args.radius
    np.savetxt(os.path.join(outdir, "confounds.txt"), confounds, fmt="%.6f",
               header=f"{args.confounds} motion regressors + WM + CSF")
    np.save(os.path.join(outdir, "confounds_full.npy"), confounds.astype(np.float64))
    report.update({"wm_voxels": int(wm_er.sum()), "csf_voxels": int(csf.sum()),
                   "brain_coverage_fraction": round(float((covered & b).sum() / b.sum()), 3)})

    # 8. ROI time series and connectivity -----------------------------------------------------------
    dos = datasets.fetch_coords_dosenbach_2010()
    coords = np.vstack([dos.rois["x"], dos.rois["y"], dos.rois["z"]]).T
    masker = NiftiSpheresMasker(seeds=coords, radius=args.radius, mask_img=brain, allow_overlap=True,
                                detrend=True, standardize="zscore_sample", low_pass=0.1, high_pass=0.01, t_r=tr)
    roi_ts = masker.fit_transform(bimg, confounds=confounds)
    np.savetxt(os.path.join(outdir, f"{args.sub}_ROISignals_dosenbach160.csv"), roi_ts, delimiter=",", fmt="%.6f")
    # raw ROI series (no detrending, filtering or regression), then a self-check of the cleaning step
    raw_masker = NiftiSpheresMasker(seeds=coords, radius=args.radius, mask_img=brain, allow_overlap=True,
                                    detrend=False, standardize=False, t_r=tr)
    roi_raw = raw_masker.fit_transform(bimg)
    np.save(os.path.join(outdir, f"{args.sub}_ROIraw_dosenbach160.npy"), np.asarray(roi_raw, np.float64))
    from nilearn import signal as nsignal
    again = nsignal.clean(np.asarray(roi_raw, np.float64), confounds=confounds, detrend=True,
                          standardize="zscore_sample", low_pass=0.1, high_pass=0.01, t_r=tr)
    ok = (np.abs(roi_ts).sum(0) > 0) & (np.asarray(roi_raw).std(0) > 0)
    diff = float(np.abs(np.corrcoef(again[:, ok].T) - np.corrcoef(roi_ts[:, ok].T)).max())
    report["raw_recleaning_max_abs_r_difference"] = round(diff, 6)
    if diff > 0.01:
        log(f"WARNING: re-cleaned raw ROI series differ from the main result (max |dr| = {diff:.4f})")
    zero = np.where(np.abs(roi_ts).sum(0) == 0)[0]
    with np.errstate(invalid="ignore", divide="ignore"):
        fc = np.corrcoef(roi_ts.T)
    fc = np.nan_to_num(fc, nan=0.0)
    np.fill_diagonal(fc, 0)
    fcz = np.arctanh(np.clip(fc, -0.999999, 0.999999))
    np.save(os.path.join(outdir, f"{args.sub}_FCz_dosenbach160.npy"), fcz)
    labels = list(dos.labels) if hasattr(dos, "labels") else [str(i) for i in range(len(coords))]
    report.update({"n_rois": int(roi_ts.shape[1]), "n_timepoints": int(roi_ts.shape[0]),
                   "rois_with_zero_signal": int(len(zero)),
                   "zero_signal_rois": [{"index": int(i), "label": str(labels[i]),
                                         "mni_xyz": [float(c) for c in coords[i]]} for i in zero]})
    if len(zero):
        log(f"WARNING: {len(zero)} ROI(s) outside BOLD coverage; their connections were set to 0 "
            "(decide at group level whether to drop these ROIs for all subjects)")
    timings["confounds_roi_fc_s"] = round(time.time() - ts, 1)

    # 9. QC images -------------------------------------------------------------------------------------
    ts = time.time()
    import matplotlib
    matplotlib.use("Agg")
    d1 = plotting.plot_anat(t1_mni_path, title=f"{args.sub} T1w in MNI (template edges)", display_mode="ortho", cut_coords=(0, -18, 17), draw_cross=False)
    d1.add_edges(tpl_path); d1.savefig(os.path.join(outdir, "qc_t1_to_mni.png")); d1.close()
    d2 = plotting.plot_anat(meanb_mni_path, title=f"{args.sub} mean BOLD in MNI (template edges)", display_mode="ortho", cut_coords=(0, -18, 17), draw_cross=False)
    d2.add_edges(tpl_path); d2.savefig(os.path.join(outdir, "qc_bold_to_mni.png")); d2.close()
    timings["qc_s"] = round(time.time() - ts, 1)

    for f in (tmp4d, tpl_path) + ((bold_mni_path,) if args.delete_bold else ()):
        if os.path.exists(f):
            os.remove(f)
    timings["total_s"] = round(time.time() - t0, 1)
    report["timings"] = timings
    json.dump(report, open(os.path.join(outdir, "report.json"), "w"), indent=2)
    log(f"done in {timings['total_s']} s -> {outdir}")


if __name__ == "__main__":
    main()
