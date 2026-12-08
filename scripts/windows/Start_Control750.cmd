@echo off
cd /d "%~dp0..\..\"
if not exist ".venv\Scripts\python.exe" (
  echo Project Python environment not found.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" -m scripts.asr.control750_gui
if errorlevel 1 pause
