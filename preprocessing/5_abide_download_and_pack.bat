@echo off
rem ABIDE Preprocessed: ready-made time series for the same 160 regions, 20 sites. No account or signature.
cd /d "%~dp0"
python abide_pack.py --data C:\Neuro\abide --out C:\Neuro_out_abide
pause
