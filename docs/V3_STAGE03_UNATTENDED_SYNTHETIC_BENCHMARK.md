# V3 Stage 03 — Fully automated research-only benchmark (no manual labeling)

The operator requested **no manual authoring of commands, family IDs, semantic labels, or one-by-one confirmation**. This supplementary runner provides exactly that for a *synthetic-domain* research diagnostic. It is **not** a substitute for independent human-labeled domain calibration and does not replace the human-evidence Phase B collector.

## One-command Windows run (PowerShell 5.1)

Switch to `feature/v3-stage03-unattended-synthetic-20261121` in GitHub Desktop and Fetch/Pull. The already configured Qwen, T36, and R2 verifier must be available. From the repository root:

```powershell
$python = "$env:LOCALAPPDATA\VoiceActionAssistant\runtime\Scripts\python.exe"
& $python -m scripts.v3_stage03_auto_benchmark run-all --out artifacts/local/v3/stage03/auto-r1 --families 4
```

For a broader synthetic run after the quick check, use a **new** output path and a larger `--families` such as `--families 20` or `--families 40`. No input, label, or confirmation questions appear. The Qwen model needs its already configured CUDA support. If a model is unavailable or the verifier model SHA does not match the original R2 SHA, the run **fails**, not silently falls back.

On interrupted runs, reuse the **same** out directory (do not re-init):

```powershell
& $python -m scripts.v3_stage03_auto_benchmark resume --out artifacts/local/v3/stage03/auto-r1
```

Generate another summary without loading any model:

```powershell
& $python -m scripts.v3_stage03_auto_benchmark report --out artifacts/local/v3/stage03/auto-r1
```

## Grounding and safety contract

- Creates distinct frozen synthetic command families and a locked `SCENARIOS.jsonl`, with a SHA256-checked manifest and fixed `calibration`, `policy`, and `holdout` groups. The groups are intended for **diagnostics only**; the tool **does not fit a real-domain temperature or deploy a policy**.
- Builds unique dummy .txt files/folders **only** under `%TEMP%\v3_stage03_auto_*\{qwen,t36}\case_*`. The app's configured user roots are ignored. Each backend has a separate scratch root.
- Runs `DesktopService.prepare(text=...)` then `cancel()`, **never** `execute()`, `service.execute`, or any confirmation. Includes explicitly negated commands and OOS guards as challenge scenarios.
- Loads the configured Qwen and T36 backends sequentially, each once, plus only the original SHA-locked R2 verifier (SHA256 `7332cb41790fa7baa93289855d2c35d939c5fad36f806b0096a06758da8f7732`). No model fine-tuning or downloads occur.
- Compares intent + frozen expected grounded arguments using an automatic generated-goal oracle. **This is not human semantic gold**. It may misjudge cases whose natural-language reading differs from the template's intended semantics.
- Reports scored and unscored Q_sem separately. A model prediction outside the five R2-scoring intents is not treated as a negative R2 probability. It never creates any y_task labels: every execution status is `not_executed`, so Q_task calibration is not evaluable.
- Saves ignored, local-only JSONL evidence, and a concise report with split counts, synthetic semantic confusion metrics at a **diagnostic threshold** 0.5, and Brier score. No data upload or Git commit.
- Reports explicitly `SYNTHETIC_REGRESSION_COMPLETE_NOT_REAL_DOMAIN_VALIDATED` rather than `task_head_validated=true`. It cannot authorize temperature calibration for real Windows, production deployment, or reliability claims.

## What cannot be automated truthfully

Real-world calibration of Q_sem needs independently labeled human-authored/voice commands from an existing annotated dataset or human raters. A model cannot reliably grade its own output and claim independent gold. Real Q_task calibration needs genuine verified Windows postconditions **including actual failures**, with appropriate sampling and domain provenance. The read-only automated benchmark intentionally cannot generate this evidence. It is permissible to proceed with the research-only Stage03 synthetic diagnostics and separately plan human-domain evidence later, but not to mark Stage03 production validation complete.

## Outputs

- `artifacts/local/v3/stage03/auto-r1/SCENARIOS.jsonl`
- `artifacts/local/v3/stage03/auto-r1/LOCK.json`
- `artifacts/local/v3/stage03/auto-r1/OBSERVATIONS_qwen.jsonl`
- `artifacts/local/v3/stage03/auto-r1/OBSERVATIONS_t36.jsonl`
- `artifacts/local/v3/stage03/auto-r1/STAGE03_AUTO_REPORT_<timestamp>.json`

The original 640 Stage02 read-only rows, the separately observed Qwen Windows pilot, R2 weights, and draft R3 FIND_FILE experiments stay untouched.
