@echo off
cd /d "%~dp0..\..\"
if not exist "%~dp0..\..\.venv-desktop\Scripts\python.exe" (
  echo Setup is required: no desktop Python environment found.
  pause
  exit /b 1
)
"%~dp0..\..\.venv-desktop\Scripts\python.exe" "%~dp0..\..\packaging\windows\diagnose.py"
set "VAA_EXIT=%ERRORLEVEL%"
pause
exit /b %VAA_EXIT%
