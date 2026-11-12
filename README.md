# Whisper-Powered-Voice-to-Action-Desktop-Assistant
A local Windows voice assistant using Whisper ASR, joint NLU, entity resolution, and neural verification for safe voice-controlled desktop actions.

## Windows application

The current desktop application is maintained on
[feature/windows-voice-assistant-app](https://github.com/amirbeigi-dev/Whisper-Powered-Voice-to-Action-Desktop-Assistant/tree/feature/windows-voice-assistant-app).
The main and research branches are separate development lines; they are not all
synchronized to the desktop application.

- [Complete Persian user guide](docs/WINDOWS_USER_GUIDE_FA.md)
- [Automatic setup and manual model fallback](docs/WINDOWS_EASY_SETUP.md)
- [Windows builds and downloadable packages](https://github.com/amirbeigi-dev/Whisper-Powered-Voice-to-Action-Desktop-Assistant/actions/workflows/windows-desktop-package.yml)

Use the artifact from a successful Windows desktop package run. Extract the
download and run dist/VoiceActionAssistant-Setup.exe. Model weights are prepared
separately; manual folder, file and ZIP selection remain available.

The user has reported successful text and microphone commands and a Notepad
launch on Windows. This does not establish acceptance of every file operation.
Typed per-action confirmation is still required; automatic execution and a
dedicated uninstaller have not been implemented in this version.
