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


## Expanded benchmark suites (G5 automated milestone)

On **Run All**, choose one of:

| Suite | Cases | Purpose |
|---|---:|---|
| smoke | 18 | Quick historical regression, same 18 existing samples |
| balanced | 256 | 32 cases per each of eight intents; mixed paraphrase and failure cases |
| stress | 800 | 100 cases per intent; broader synthetic text stress |

These benchmarks are generated deterministically with seed 17 and a family-split
manifest. The generated cases contain ordinary, paraphrased, missing-field,
ambiguous duplicate-entity, simulated ASR typo, unavailable entity and other
styles. Generated registries use fictional synthetic:// identifiers.

For **real local Qwen or DistilBERT inference**, each model runs once over
every case in the selected suite. Increasing fixture Repeat only repeats
deterministic pipeline checks and DOES NOT add independent model samples.
A larger suite can be more computationally demanding on limited hardware.
Choose balanced before stress; use smoke to debug model paths.

Each new run stores the dataset under its own private run directory:

    dataset/cases.jsonl
    dataset/registry.json
    dataset/manifest.json

And each model's separate results include:

    qwen/summary.json
    qwen/error_cases.csv
    distilbert/summary.json
    distilbert/error_cases.csv

Reports separate intent accuracy, slot exactness, entity-target correctness
on labeled generated cases, proposed wrong action candidates, clarification
routing and p50/p95 parser time. NO real Windows action or confidence-calibrated
decision occurs. Wrong-action metrics are about **proposals** only, not
executed actions. The generator compares intended entity IDs separately
from a matching resolution status; an unresolved wrong slot is not treated
as a correctly extracted slot.

**No new microphone recordings are required.** These are simulated typed
commands and synthetic ASR-like corruptions. They do NOT measure genuine
Whisper WER or independent spoken-command generalization. To calibrate Verifier
for live actions, later work must incorporate legitimately obtained real ASR
observations and independent human-reviewed correctness labels. A public
licensed speech corpus (if applicable) or previously consented recordings
can reduce repeated personal voice collection; TTS-generated speech must
remain separately labeled synthetic. Benchmark predictions cannot simply be
re-labeled with model self-judgment and presented as truth.

Verifier overlay training and post-clarification re-scoring are NOT
automatically enabled by selecting balanced/stress; this is the G5
data/diagnostics phase feeding the later G6 controlled experiment.


## Verifier training preparation without personal voice recording

When a real local Qwen/T36 model runs on the generated balanced/stress
suite, the lab automatically writes:

    qwen/verifier_proxy_queue.jsonl
    distilbert/verifier_proxy_queue.jsonl

This file joins the model's observed parsing errors to the generator's
reference intent, slots, family IDs, intended entities and split. It
prioritizes potential wrong-action proposals for review, and includes
synthetic proxy semantic/task labels only when the outcome is grounded.

IMPORTANT: This is **a research training-candidate queue**, NOT a new
Verifier checkpoint, NOT actual semantic/task model scores, and NOT an
independent real speech calibration. Proxy labels are marked
human_reviewed=false, real_asr=false, calibration_eligible=false.
Unresolved/ambiguous proposals have unknown task labels (null), not 0.
The existing calibration gate refuses these rows.

The planned G6 Verifier experiment may use synthetic proxy labels for
controlled *synthetic-domain* fit/ablation, but must remain in a new run
and compare against a separate real, consented, human-reviewed holdout
before claiming live confidence or enabling any reduced confirmation.
No automatic permission to execute Windows commands is added.

Possible future low-effort real data sources: previously consented
recordings + existing ASR logs (if explicitly permitted), or a
properly licensed speech corpus aligned with this task. TTS can add
ASR-noise augmentation but stays synthetic. No need to personally
record hundreds of new clips; an independent human-reviewed subset
remains necessary for credible deployment calibration.
