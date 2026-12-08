@echo off
cd /d "%~dp0..\..\"
echo Installs the CUDA 12.8 PyTorch wheel in this app's environment.
echo Requires a compatible NVIDIA GPU and driver. Existing model weights are reused.
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0..\..\packaging\windows\setup.ps1" -TorchMode CUDA128
set "VAA_EXIT=%ERRORLEVEL%"
pause
exit /b %VAA_EXIT%
