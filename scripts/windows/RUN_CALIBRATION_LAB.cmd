@echo off
setlocal EnableExtensions
cd /d "%~dp0..\..\"
echo ================================================
echo V2 CALIBRATION LAB - DRY RUN ONLY
echo No Windows commands or file actions will execute.
echo Existing models and calibration files are unchanged.
echo ================================================
py -3.11 -m scripts.calibration_lab_batch --repeat 5
if errorlevel 1 (
  echo.
  echo Batch failed: check Python 3.11 and dependencies.
  echo Install: py -3.11 -m pip install numpy jsonschema rapidfuzz
  pause
  exit /b 1
)
echo.
echo Report saved under artifacts\local\calibration_lab\runs
echo No Confirm is required for research-only replay.
pause
