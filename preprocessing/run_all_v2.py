"""
Preprocess every subject of one dataset. Safe to stop (Ctrl+C) and start again: finished subjects are skipped.

  python run_all_v2.py --bids C:\\Neuro\\ds005917 --out C:\\Neuro_out_v6_ds005917 --ses ses-b0
  python run_all_v2.py --bids C:\\Neuro\\ds006731 --out C:\\Neuro_out_v6_ds006731 --ses ses-1

Add  --only sub-MOA101  to test one subject first.
At the end (or at any time with --zip-only) it writes <dataset>_results.zip, the only file to upload.
"""
import argparse, csv, glob, json, os, subprocess, sys, time, zipfile

SMALL = ("_FCz_dosenbach160.npy", "_ROIraw_dosenbach160.npy", "_ROISignals_dosenbach160.csv", "report.json",
         "fd_power.txt", "motion_params.txt", "confounds.txt", "confounds_full.npy", ".png")
ap = argparse.ArgumentParser()
ap.add_argument("--bids", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--ses", default=""); ap.add_argument("--only", nargs="*"); ap.add_argument("--zip-only", action="store_true")
ap.add_argument("--keep-bold", action="store_true", help="keep the large MNI-space BOLD files (needs much more disk space)")
a = ap.parse_args()
name = os.path.basename(os.path.normpath(a.bids)); here = os.path.dirname(os.path.abspath(__file__))
os.makedirs(a.out, exist_ok=True); log_path = os.path.join(a.out, "run_log.txt")

groups = {}
pt = os.path.join(a.bids, "participants.tsv")
if os.path.exists(pt):
    with open(pt, encoding="utf-8-sig") as f:
        groups = {r["participant_id"]: r.get("group", "") for r in csv.DictReader(f, delimiter="\t")}
else:
    print("WARNING: participants.tsv not found in", a.bids)
subs = sorted(os.path.basename(p) for p in glob.glob(os.path.join(a.bids, "sub-*"))
              if glob.glob(os.path.join(p, a.ses, "func", "*task-rest*_bold.nii*")))
skip = [s for s in subs if groups.get(s) == "BP"]            # bipolar participants are not in the plan
subs = [s for s in subs if s not in skip]
if a.only: subs = [s for s in subs if s in a.only]
print(f"{name}: {len(subs)} subjects to process; {len(skip)} bipolar participants left out.")
failed = []
if not a.zip_only:
    for i, s in enumerate(subs, 1):
        if os.path.exists(os.path.join(a.out, s, "report.json")):
            print(f"[{i}/{len(subs)}] {s}: already done"); continue
        print(f"[{i}/{len(subs)}] {s}: running ...", flush=True); t0 = time.time()
        cmd = [sys.executable, os.path.join(here, "preprocess_v2.py"), "--bids", a.bids, "--sub", s, "--out", a.out]
        if a.ses: cmd += ["--ses", a.ses]
        if not a.keep_bold: cmd += ["--delete-bold"]
        r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        m = (time.time() - t0) / 60
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(f"\n===== {s} ({m:.1f} min) exit code {r.returncode}\n{r.stdout[-3000:]}\n{r.stderr[-3000:]}")
        if r.returncode: failed.append(s)
        print(f"    {'FAILED, see run_log.txt' if r.returncode else 'finished'} after {m:.1f} min", flush=True)
done = [s for s in subs if os.path.exists(os.path.join(a.out, s, "report.json"))]
print(f"\nDone {len(done)}/{len(subs)}. Failed this run: {', '.join(failed) or 'none'}")
z = os.path.join(a.out, f"{name}_results.zip")
with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as f:
    for root, _, files in os.walk(a.out):
        for n in files:
            if n.endswith(SMALL) or n == "run_log.txt":
                p = os.path.join(root, n); f.write(p, os.path.relpath(p, a.out))
    for extra in ("participants.tsv", "participants.json", os.path.join("phenotype", "phenotype.tsv"), os.path.join("phenotype", "phenotype.json")):
        p = os.path.join(a.bids, extra)
        if os.path.exists(p): f.write(p, os.path.basename(p))
print(f"Results saved to: {z}  ({os.path.getsize(z)/1e6:.1f} MB)")
