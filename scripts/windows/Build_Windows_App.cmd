@echo off
cd /d "%~dp0..\..\"
py -3.11 -m venv .venv-build
if errorlevel 1 goto failed
.venv-build\Scripts\python.exe -m pip install -r packaging\windows\requirements-build.txt
if errorlevel 1 goto failed
.venv-build\Scripts\python.exe packaging\windows\build_bundle.py %*
if errorlevel 1 goto failed
echo Windows bundle built. See dist folder. Extract the entire ZIP before setup.
pause
exit /b 0
:failed
echo Build failed. Inspect the error above. Existing output is never removed.
pause
exit /b 1
