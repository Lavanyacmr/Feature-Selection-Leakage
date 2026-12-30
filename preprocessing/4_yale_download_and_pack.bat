@echo off
rem Yale dataset ds007286 (CC0): ready-made resting time series and matrices only, about 1.3 GB. Run again if it stops.
cd /d "%~dp0"
aws s3 sync --no-sign-request s3://openneuro.org/ds007286 C:\Neuro\ds007286 --exclude "*" --include "participants.*" --include "phenotype/*" --include "derivatives/MC_Shen268/*task-rest*_matrix.*" --include "derivatives/roimean_Shen268/*task-rest*_timeseries.*" --include "derivatives/mriqc/*task-rest*_bold.json"
if errorlevel 1 (
  echo Download stopped before the end. Run this file again.
  pause
  exit /b 1
)
python yale_pack.py --root C:\Neuro\ds007286 --out C:\Neuro_out_yale
pause
