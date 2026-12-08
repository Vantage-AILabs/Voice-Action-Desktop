@echo off
cd /d "%~dp0..\..\"
if not exist "%~dp0..\..\.venv-desktop\Scripts\pythonw.exe" (
  echo Run Setup_Voice_Assistant.cmd or Setup_Voice_Assistant_GPU.cmd first.
  pause
  exit /b 1
)
start "Voice Action Assistant" /d "%~dp0..\..\" "%~dp0..\..\.venv-desktop\Scripts\pythonw.exe" -m src.desktop_app.entrypoint
