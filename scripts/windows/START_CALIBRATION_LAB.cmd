@echo off
setlocal EnableExtensions
cd /d "%~dp0..\..\"
if not exist "%~dp0..\..\VoiceAssistantCalibrationLab.exe" (
  echo Missing VoiceAssistantCalibrationLab.exe. Extract the full Windows ZIP first.
  pause
  exit /b 1
)
start "" "%~dp0..\..\VoiceAssistantCalibrationLab.exe"
