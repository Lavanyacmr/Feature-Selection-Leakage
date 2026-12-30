"""
Run preprocess.py for every subject in a BIDS folder, one after another.

- Skips subjects that are already finished (report.json exists), so you can stop it
  and start it again at any time.
- If one subject fails, it writes the error to run_log.txt and moves on to the next.
- At the end it makes results_for_upload.zip with only the small files needed for
  the analysis (connectivity matrices, ROI signals, motion, QC images, reports).

Usage (Windows example):
  python run_all.py --bids "C:\\Neuro\\ds002748" --out "C:\\Neuro_out"
"""
import argparse
import glob
import os
import subprocess
import sys
import time
import zipfile

SMALL_FILES = ("_FCz_dosenbach160.npy", "_ROISignals_dosenbach160.csv", "report.json",
               "fd_power.txt", "motion_params.txt", "confounds.txt", ".png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bids", required=True, help="folder that contains sub-01, sub-02, ...")
    ap.add_argument("--out", required=True, help="folder where results will be written")
    ap.add_argument("--only", nargs="*", help="optional: run only these subjects, e.g. sub-01 sub-02")
    args = ap.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    script = os.path.join(here, "preprocess.py")
    os.makedirs(args.out, exist_ok=True)
    log_path = os.path.join(args.out, "run_log.txt")

    subs = sorted(os.path.basename(p) for p in glob.glob(os.path.join(args.bids, "sub-*"))
                  if glob.glob(os.path.join(p, "func", "*bold.nii*")))
    if args.only:
        subs = [s for s in subs if s in args.only]
    print(f"Found {len(subs)} subjects with resting-state data.")

    done, failed = 0, []
    for i, sub in enumerate(subs, 1):
        if os.path.exists(os.path.join(args.out, sub, "report.json")):
            print(f"[{i}/{len(subs)}] {sub}: already done, skipping")
            done += 1
            continue
        print(f"[{i}/{len(subs)}] {sub}: running ...", flush=True)
        t0 = time.time()
        res = subprocess.run([sys.executable, script, "--bids", args.bids, "--sub", sub, "--out", args.out],
                             capture_output=True, text=True)
        mins = (time.time() - t0) / 60
        with open(log_path, "a", encoding="utf-8") as log:
            log.write(f"\n===== {sub}  ({mins:.1f} min)  exit code {res.returncode} =====\n")
            log.write(res.stdout[-3000:])
            log.write(res.stderr[-3000:])
        if res.returncode == 0:
            done += 1
            print(f"    finished in {mins:.1f} min")
        else:
            failed.append(sub)
            print(f"    FAILED after {mins:.1f} min - see run_log.txt")

    print(f"\nDone: {done}/{len(subs)}.  Failed: {', '.join(failed) if failed else 'none'}")

    zip_path = os.path.join(args.out, "results_for_upload.zip")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for root, _, files in os.walk(args.out):
            for f in files:
                if f.endswith(SMALL_FILES) or f == "run_log.txt":
                    full = os.path.join(root, f)
                    z.write(full, os.path.relpath(full, args.out))
    print(f"Results saved to: {zip_path}")


if __name__ == "__main__":
    main()
