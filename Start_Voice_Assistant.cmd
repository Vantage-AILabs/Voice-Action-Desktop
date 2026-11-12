@echo off
cd /d "%~dp0"
if not exist .venv-desktop\Scripts\python.exe (
  echo Run Setup_Voice_Assistant.cmd first.
  pause
  exit /b 1
)
.venv-desktop\Scripts\python.exe -m src.desktop_app.gui
if errorlevel 1 pause
