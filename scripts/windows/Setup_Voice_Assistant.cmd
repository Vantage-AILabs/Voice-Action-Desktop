@echo off
cd /d "%~dp0..\..\"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0..\..\packaging\windows\setup.ps1" -TorchMode Existing
set "VAA_EXIT=%ERRORLEVEL%"
pause
exit /b %VAA_EXIT%
