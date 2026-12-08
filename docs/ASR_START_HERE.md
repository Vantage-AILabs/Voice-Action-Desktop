# Barbod: first ASR pilot

Status: interface foundation, not completed ASR training. Design authority: Master Handoff 2.0.0, sections 8, 9, 27 and 33. Training remains in Colab; deployment remains local Windows.

## First run: no model and no installation

Open the repository root with the Python 3.11 environment already created:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests/asr -v
.\.venv\Scripts\python.exe -m src.asr.pilot --smoke
```

Expected: eight unit tests pass and a new artifacts/local/asr/asr-<timestamp>-<random>/ directory contains result.json and run.json. Runs have unique names and existing runs are not overwritten. These outputs are ignored by Git. Back up a completed run directory to its own Drive experiment folder when needed; a code-only backup does not include it.

The smoke result is explicitly a handwritten mock fixture. No microphone is read, no speech/model is downloaded, no training occurs and no file action is executed. It checks the existing ASRResult adapter and illustrates critical-span masks. Its transcript and scores are not measured recognition results.

## What is implemented

- AudioRecord metadata and SHA256 for mono PCM16, 16 kHz WAV, 0 < duration <=10 seconds. Wrong formats, empty/overlong input and truncated WAV fail explicitly. This bounded app pilot does not resample or support FLAC yet; never relabel a sample rate. Public long-recording evaluation needs its separate segmentation path.
- Existing ASRResult fields are preserved. Optional missing confidence stays null. Empty decoded text has no_usable_speech status, not an executable request.
- ASR segment evidence is separate from the shared dataclass until consumer review. Duration-weighted avg_logprob and maximum no_speech_prob follow the handoff; missing any contributing score makes that aggregate null. These scores are not calibrated correctness probabilities.
- Critical-span masks operate on original Unicode full-text offsets; overlap upweights once and zero-length control offsets are not marked critical. Real Whisper byte/offset alignment and PAD/EOS/decoder-shift checks are still pending.
- A real faster-whisper inference entrypoint is provided but has not been run with actual model weights in the authoring environment.

## Later: real frozen Turbo inference

Do not install on every teammate's machine or start a bulk training job yet. For a separately selected inference environment:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements/asr-pilot.txt
.\.venv\Scripts\python.exe -m pip freeze > artifacts/local/asr-pilot-environment.txt
.\.venv\Scripts\python.exe -m src.asr.pilot --audio data/local/command.wav --model-dir artifacts/local/turbo-ct2 --device cpu --compute-type int8
```

Only run after the actual WAV and locally downloaded/converted model exist. The model directory must be a reviewed CTranslate2 conversion of openai/whisper-large-v3-turbo; an original Transformers safetensors directory is not directly interchangeable. The official faster-whisper v1.2.1 model map lists mobiuslabsgmbh/faster-whisper-large-v3-turbo. Pin and record its actual revision before download. No model is downloaded implicitly by our CLI. The path check verifies structure, not original model-family provenance. File hashes in each real run bind the exact local model files.

CPU/int8 is a feasibility route, not the chosen release precision. CUDA/float16 requires a separate compatible GPU environment check. Actual model installation, inference, Windows execution and CPU/GPU resource use remain unverified. A changed precision/backend will need new producer evidence and later calibration.

Language=en, task=transcribe, beam=1, temperature=0, no VAD, no word timestamps, no prior-text conditioning, no text timestamp tokens. These are a greedy pilot configuration, not a development-selected winner. The model needs no gold transcript during generation.

Cold loading and the first inference are logged separately. Neither is a warm p95, full application latency or a WER benchmark. A backend exception writes failed run metadata and exits with an error; no successful result is fabricated. Critical-word confidence is null because the predicted critical-word/word-alignment stage is missing.

## Next gates, in order

1. Run the offline tests/smoke on Barbod's Windows environment and preserve output.
2. Review ASR evidence fields with NLU/verifier consumers; see docs/decisions/2026-10-28-asr-pilot.md.
3. Inspect actual Colab accelerator and data locations. Pin Turbo base/processor and test real whole-sentence token masks, PAD/EOS preservation and label shift.
4. Run tiny rank-8 LoRA forward/backward/update, save/reload/resume and merge/export comparisons. Record actual results, not just notebook cells.
5. Acquire/audit SLURP and data families; separate upstream-fit/reserve/model-selection/temperature/policy/test before matched training. Keep Desktop and SLURP profiles separate.
6. Only then run the matched ordinary/weighted experiment budget. Preserve seed 17, comparison limits and the report's dates. No recruitment, OOF refit or model screening is introduced.

## Source/API references

- https://github.com/SYSTRAN/faster-whisper/blob/v1.2.1/faster_whisper/transcribe.py
- https://github.com/SYSTRAN/faster-whisper/blob/v1.2.1/faster_whisper/utils.py
- https://huggingface.co/openai/whisper-large-v3-turbo/blob/main/config.json

The optional faster-whisper 1.2.1 top-level pin is an API-reviewed candidate, not a complete tested dependency lock. Full training dependencies are intentionally not added to requirements/train.txt yet.
