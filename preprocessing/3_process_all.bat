@echo off
rem Processes 92 subjects. Keeps the large MNI-space scans (roughly 10-20 GB in total) so a second atlas can be extracted later.
rem You can stop with Ctrl+C and start again: finished subjects are skipped.
cd /d "%~dp0"
python run_all_v2.py --bids C:\Neuro\ds006731 --out C:\Neuro_out_v6_ds006731 --ses ses-1 --keep-bold
python run_all_v2.py --bids C:\Neuro\ds005917 --out C:\Neuro_out_v6_ds005917 --ses ses-b0 --keep-bold
pause
