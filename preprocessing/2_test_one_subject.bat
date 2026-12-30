@echo off
rem Processes ONE subject of each dataset. Check that both say "finished" before starting the full run.
cd /d "%~dp0"
python run_all_v2.py --bids C:\Neuro\ds006731 --out C:\Neuro_out_v6_ds006731 --ses ses-1 --keep-bold --only sub-HVS1
python run_all_v2.py --bids C:\Neuro\ds005917 --out C:\Neuro_out_v6_ds005917 --ses ses-b0 --keep-bold --only sub-MOA101
pause
