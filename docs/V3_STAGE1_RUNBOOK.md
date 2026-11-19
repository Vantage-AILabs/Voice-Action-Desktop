# V3 Stage 1 — Qwen-First Runtime, Frozen Model Inventory & Non-Executing Calibration Lab
Date: 2026-11-19 | Branch: `v3`
Status: **code and synthetic CI gate implemented; real local-model smoke and paired-model baseline require the user's Windows machine**.

## Goal and scope
- Product: `qwen_only` is the default; `distilbert_only` is available as a manually selected alternative. The user may switch in the Assistant for each subsequent request. Comparison remains read-only. If Qwen is unavailable or parsing fails, **do not silently fall back to T36**.
- Research: continue with the previous Calibration Lab (without later T36 retraining UI), using actual existing model checkpoints, same fixed cases, and strict synthetic-vs-real provenance.
- Do NOT re-train Whisper, Qwen, DistilBERT T36, or Verifier in Stage 1.
- Do NOT alter real files or auto-approve action by a model score. A production file operation still needs complete approved targets, fresh checks and human confirmation.

## Frozen code base and initial provenance
- V3 created from `980ac693806c1e9cb364c901c068e0167816bcd1`, the historical pre–T36 Training Calibration Lab.
- The older lab can run `smoke=18`, `balanced=256`, `stress=800` generated case suites with synthetic registry; seed 17. `256/800` are synthetic text, not an independent real user/audio corpus.
- The V3 daily UI now exposes only `qwen_only`, `distilbert_only`, and `compare_no_execute`. Legacy `primary_fallback` settings are migrated to `qwen_only` on V3 app launch.
- Lower-level `UnifiedNLURuntime` preserves its original `primary_fallback` option **only for historical research/legacy tests**, not the V3 daily product.
- Local user's model paths, actual checkpoint file hashes, CUDA driver availability and live latency **cannot be inferred from CI** and must be captured locally.

## A. Obtain the V3 Windows binaries
From GitHub Actions workflow for `v3`:
- `Windows desktop package`: Windows EXE and ZIP (source code and mocked tests do not include model weights).
- `V2 Verifier Calibration Lab (no execution)`: `VoiceAssistant-CalibrationLab-Windows-x64` artifact — this is the prior pre–T36-Train Lab with 18/256/800 and corrected entity metrics.
The workflows are configured for `v3`. Download the *complete* archive, extract to a separate directory, and do not overwrite the old V1/V2 install without backup. Windows-hosted CI does not certify the user's local GPU/microphone.

## B. Pin model file checksums without exporting private paths
If working with a checkout of `v3`:
```powershell
git fetch origin
git switch v3
git pull --ff-only origin v3
py -3.11 -m scripts.v3_stage1_model_lock --out artifacts/local/v3/stage1/model_lock.json
```
The script is read-only except for writing the local manifest. It reads:
`%LOCALAPPDATA%\VoiceActionAssistant\desktop-config.json`.
It hashes selected local release files:
- Qwen adapter: `adapter_config.json`, `adapter_model.safetensors`; base existence and optional base config/index.
- DistilBERT T36: `portable_inference.py`, `model/model.pt`.
- Verifier: `model.safetensors`, encoder config, optional `overlay` and `calibration` files (required for complete release evidence).
- Whisper: `model.bin`, `config.json`.
- To also hash large cached Qwen base weights (optional, potentially expensive):
  `py -3.11 -m scripts.v3_stage1_model_lock --full-qwen-base --out artifacts/local/v3/stage1/model_lock_full.json`.

This JSON stores only component names, relative file names, SHA-256, size, selected CPU/CUDA and missing status — never local absolute paths or spoken audio. `artifacts/local/` is .gitignored. **A hash file proves local bytes only; it does not prove the model loaded or achieved any benchmark result.**

If the script prints `MISSING FILES`, do not count the model as verified. Inspect the Model Lab's saved configuration; do not rename model files to make the test pass.

## C. Check explicit daily model selection
1. Open the **new V3** Windows application. Existing installed V2 still uses its earlier behavior until upgraded.
2. Open **Model Lab** and verify local model selections exist: Qwen adapter and base, DistilBERT T36, Whisper and Verifier; device `cuda` for Qwen when supported and `cpu` for T36 as needed.
3. Click **Load configured models for daily use** on Assistant.
4. Ensure NLU selection shows `qwen_only` by default (also after a saved V2 `primary_fallback` value).
5. Use manual text `open notepad`, choose `qwen_only`, and inspect trace: selected backend `qwen_4b_qlora`, **no fallback**. This is a local test, not a claim of success yet.
6. Choose `distilbert_only` and repeat. Inspect trace: selected backend `distilbert_t36`.
7. Choose `compare_no_execute`: comparison must not prepare review/execute. Return to `qwen_only`.
8. Test Qwen-not-loaded behavior: it must report `nlu_unavailable`, not run DistilBERT. Use disposable approved workspace and never confirm a mutation for this gate.

## D. Run Calibration Lab smoke with **actual frozen weights** (non-executing)
1. Open `VoiceAssistantCalibrationLab.exe` from the complete ZIP produced by the V3 Calibration Lab workflow, *not* the later Train T36 tab version.
2. **Models:** Import previously saved model locations (may auto-import), enable Qwen and DistilBERT separately. Select Qwen adapter directory, matching cached Qwen base, CUDA; choose T36 model directory, CPU; validate files.
3. Select existing Python 3.11 with the previously working Torch/Transformers dependencies; Lab EXE is only the front end.
4. **Run All:** select `smoke` (18 cases), repeat=1, run both enabled model backends. Fixture-only runs are not real model inference; check each backend's report and confirm model rows actually ran.
5. **Reports:** open the run directory beneath `%LOCALAPPDATA%\VoiceActionAssistant\CalibrationLab\runs\<run_id>`. Save or inspect `qwen/summary.json`, `distilbert/summary.json`, `qwen/error_cases.csv`, `distilbert/error_cases.csv`, plus dataset manifest and overall summary. Preserve any error logs.
6. Only if both backend runs succeeded, run `balanced` (256 cases) using unchanged model paths/config. Do **not** run 800 before checking 256. Stress 800 is reserved for Stage 3 on matched/frozen conditions.
7. Do **not** enable Verifier Calibration using synthetic proxy queue as if it were human gold. The old Lab does **not** train a new Q_task or reduce Windows confirmations.

## Stage 1 acceptance matrix
| Gate | Status | Evidence needed |
|---|---|---|
| V3 source isolated, documentation versioned | Code complete | `v3` Git commits, V3 plan and worklog |
| Daily Qwen default + explicit DistilBERT manual | Code complete; Windows CI tests | GUI `qwen_only`, explicit T36, no silent fallback; mocked Windows CI tests |
| Legacy fallback migrated safely | Code complete; Windows CI tests | unit/GUI regression |
| Previous Lab retained + non-executing build | Code complete; CI fixtures | Windows/Linux CI result and ZIP |
| Model checkpoint SHA inventory | Prepared; local pending | redacted `model_lock.json` from user's PC |
| Live local Qwen/T36 loading and 18-case smoke | NOT VERIFIED | genuine backend inference reports, not fixtures |
| Matched 256-case Qwen/T36 baseline | NOT VERIFIED | same dataset manifest and backend reports |
| Live microphone/8-intent end-to-end | Not Stage 1 | addressed in later Product acceptance |
| Q_task validated real calibration | Not Stage 1 | addressed in R3–R5 |

## Reporting: keep a coherent research record
For the next worklog entry, record:
`stage_1_run_id`, UTC date, checkout commit SHA, model_lock manifest SHA, Lab source commit, suite=18/256, seed=17, dataset/registry/manifest SHA, Qwen model adapter SHA, T36 model SHA, verifier release SHA, environment CUDA/CPU and torch version, model errors, latency p50/p95, per-intent denominators and Entity Correct/Safe Abstention/Unsafe Selection.
Distinguish synthetic test counts from real spoken-command metrics. Never paste private audio, real private workspace names or local personal paths into a public report. GitHub may be private now, but research metadata should remain privacy-safe.


## V3 confirmation UX — review.phrase, not the request_id
On the V3 Assistant screen, a framed **ACTION CONFIRMATION — exact phrase** panel is displayed **above** the long observation/debug JSON. When a valid executor review is ready:
1. Read the exact phrase in the selectable read-only field, e.g. `CONFIRM 61E2E2FA` (illustrative; **not** reusable between requests).
2. Click **Copy confirmation phrase** or select it manually.
3. Inspect the action target/intent, paste the full phrase into **Paste exact phrase here**, and click **Execute reviewed action** only when intended.
4. New command, model mode switch, cancellation, clarification without a final review, or attempted execution clears/disables the previously displayed phrase. An expired token requires a fresh preview.

The required phrase lives at `review.phrase` in the JSON. `review.token` is an internal executor token, while `request_id` and `proposal_fingerprint` are diagnostics; **neither is the text to paste**. Copying the phrase does not fill the input and does not execute anything.
This fix does not introduce voice-only confirmation or fuzzy application-name selection; both are tracked as separate future Product P3 items in `V3_MASTER_PLAN.md`.
