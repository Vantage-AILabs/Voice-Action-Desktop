"""Speak local guidance without routing prompt text through a shell."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess


class SpokenPrompts:
    def __init__(self):
        self.process = None

    def stop(self):
        process = self.process
        if process is not None and process.poll() is None:
            process.terminate()
            process.wait(timeout=1)
        self.process = None

    def speak(self, text):
        if os.name != "nt":
            return
        self.stop()
        powershell = Path(os.environ.get("SystemRoot", r"C:\Windows")) / (
            "System32/WindowsPowerShell/v1.0/powershell.exe")
        script = (
            "[Console]::InputEncoding = [System.Text.Encoding]::UTF8; "
            "Add-Type -AssemblyName System.Speech; "
            "$voice = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
            "try {$voice.Speak([Console]::In.ReadToEnd())} finally {$voice.Dispose()}"
        )
        process = subprocess.Popen(
            [str(powershell), "-NoProfile", "-NonInteractive", "-Command", script],
            stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        self.process = process
        with process.stdin as pipe:
            pipe.write(text.encode("utf-8"))
