# Voice Assistant — Calibration Lab GUI (Windows x64)

The calibration lab is a separate research program built on
feature/verifier-calibration-lab, without modifying the original Voice Assistant
or its installed models.

## Get and launch

1. In the GitHub Actions page for the Calibration Lab build, download
   VoiceAssistant-CalibrationLab-Windows-x64 artifact (ZIP).
2. Extract the COMPLETE ZIP into a new folder. The EXE uses the accompanying
   source/fixture files; do not copy only the EXE.
3. Double-click VoiceAssistantCalibrationLab.exe or START_CALIBRATION_LAB.cmd.
4. Use Models tab to inspect automatically imported paths from the old Assistant:

       %LOCALAPPDATA%\VoiceActionAssistant\desktop-config.json

   The saved runtime Python is imported separately from:

       %LOCALAPPDATA%\VoiceActionAssistant\runtime-location.json

   The lab does NOT modify either old app file or change its approved apps.
5. If old files moved, use Browse once for Qwen adapter, base or T36.
   Selections persist in the NEW separate file:

       %LOCALAPPDATA%\VoiceActionAssistant\CalibrationLab\config.json

   Verifier release, overlay and calibration paths can be inspected;
   no automatic retraining occurs.
6. Select existing Python 3.11 with required packages. Prefer the
   previous Voice Assistant's .venv-desktop/Scripts/python.exe,
   automatically detected from its saved runtime. If it was removed,
   Browse to another Python 3.11 environment. The GUI EXE opens without
   external Python; running model benchmarks requires the external runtime.
7. In Run All, select repeat count and click Run All Benchmarks. There are
   no per-command Confirm prompts or Windows file operations.
8. In Reports, inspect output files under:

       %LOCALAPPDATA%\VoiceActionAssistant\CalibrationLab\runs\<unique_run_id>

## Tabs

- Run All: 18 frozen fixture commands times N, plus each enabled local
  Qwen/T36 parser once over all 18 TEXT inputs; safe console and progress.
- Models: Import from previous Assistant, browse saved releases, validate file
  presence and Python environment; no weights are downloaded or moved.
- Reports: Previous batches and model failures, with CSV/JSON/Markdown stored
  privately in a stable Windows user folder.
- Verifier Audit: Opt-in evidence-gated temperature audit; defaults OFF.

## Correct interpretation

Fixture replay is NOT real model accuracy. Optional Qwen/T36 inference uses
actual weights but SYNTHETIC TEXT (not microphone audio). Verifier audit requires
trusted, independently human-labeled scored real ASR predictions and disjoint
data families; fake fixtures cannot validate live risk.

The Verifier after-clarification null-score issue remains a separate G4/G6
integration/training task. No checkpoint is fitted or changed by this GUI.
No research score can authorize desktop file execution.

## Troubleshooting

- Only fixtures ran: enable model checkboxes on Models tab.
- Model errors: Check Python 3.11, torch/transformers dependencies and release
  folder structure. Prefer the old app's working .venv-desktop environment.
- Qwen needs local CUDA, base and matching adapter; this lab downloads nothing.
- Model paths moved: Browse once. Stable saved config survives new ZIP versions.
- Reports: Open Reports tab, use Open reports folder.
- Do NOT run as administrator.

For source-only usage:

    py -3.11 -m scripts.calibration_lab_gui

The older RUN_CALIBRATION_LAB.cmd CLI remains available in the source repo.
