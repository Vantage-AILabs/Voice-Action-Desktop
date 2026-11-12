@echo off
cd /d "%~dp0"
py -3.11 -m venv .venv-desktop
if errorlevel 1 goto failed
.venv-desktop\Scripts\python.exe -m pip install -r requirements-desktop-app.txt
if errorlevel 1 goto failed
echo Setup complete. Configure existing local model releases in Model Lab.
pause
exit /b 0
:failed
echo Setup failed. Install Python 3.11 x64 with Tk and check the error above.
pause
exit /b 1
