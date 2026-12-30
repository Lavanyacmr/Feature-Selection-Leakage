@echo off
rem Downloads only the scans needed (about 5.7 GB). If the internet drops, run this file again: finished files are skipped.
where aws >nul 2>nul
if errorlevel 1 (
  echo The AWS tool is not installed. Run:  winget install Amazon.AWSCLI
  echo Then close this window and start this file again.
  pause
  exit /b 1
)
aws s3 sync --no-sign-request s3://openneuro.org/ds006731 C:\Neuro\ds006731 --exclude "*" --include "participants.*" --include "sub-*/ses-1/func/*task-rest*" --include "sub-*/ses-1/anat/*T1w*"
if errorlevel 1 goto failed
aws s3 sync --no-sign-request s3://openneuro.org/ds005917 C:\Neuro\ds005917 --exclude "*" --include "participants.*" --include "task-rest*" --include "phenotype/*" --include "sub-*/ses-b0/func/*task-rest*" --include "sub-*/ses-b0/anat/*T1w*" --include "sub-MOA136/ses-d2/anat/*T1w*"
if errorlevel 1 goto failed
echo.
echo Both downloads finished.
pause
exit /b 0
:failed
echo.
echo Download stopped before the end. Run this file again to continue.
pause
