# V3 — Build and train Q_sem + Q_task now (research synthetic track)

Date: 2026-11-20. Branch: \`v3\`. **No pilot, no thousands of manual annotations, no new Qwen/T36 training.** The live Qwen/T36 synthetic evaluation \`artifacts/local/v3/synthetic/full-v2-001\` can continue unchanged; **none of these commands touches that folder**, pauses it, or changes model releases.

## What is implemented, not merely planned

1. **Full existing synthetic dual-head dataset** — \`scripts/v3_verifier_synthetic_data.py\` SHA-verifies all original \`Voice_Assistant_Dataset_V2\` sources and converts **6,080 existing semantic candidate pairs** from the published source splits into model inputs, independent \`y_sem\` programmatic labels, and **synthetic task-proxy labels** determined by comparing programmatic original goals to candidate intent, arguments, and fictional Registry entities. No Excel. A matching \`FIND_FILE\` has **\`y_task=null\`**, because this fixture has no actual search-result evidence. Missing/ambiguous candidates also remain null instead of becoming false failures. Training features are generated **ONLY from candidate and synthetic registry**, never from the hidden goal or reference correctness. The 12 numeric values + 12 missing masks match \`src/verifier/features.py\`.
2. **Train BOTH Verifier heads** — \`scripts/v3_verifier_synthetic_train.py\` initializes \`src/verifier/model.Verifier\` from your **existing local** \`model.safetensors\`, \`encoder_config/\`, \`tokenizer/\`, and trains \`Q_sem\` and \`Q_task\` jointly via masked binary cross-entropy. The DistilBERT text encoder is frozen by default to avoid destabilizing the known base; the text projection, semantic head, numeric projection and task head learn. Optional \`--unfreeze-encoder\` for a deliberately more expensive experiment. Best epoch is selected **only** on \`model_select\`, never on final test. Writes self-contained **new** model and provenance/metric report, without altering the original verifier or NLU models.
3. **Research-only calibration/risk report** — \`scripts/v3_verifier_synthetic_calibrate.py\` fits separate temperatures on \`temperature_calibration\`, chooses proxy-risk thresholds only on \`policy_tuning\` and reports Brier/ECE/NLL and risk/coverage on frozen \`final_test\`. It **does not generate a production calibration JSON, overwrite Model Lab settings, or authorize OS actions.**

**Important source distinction:** The above 6,080 pairs are **synthetic candidate contrasts**, **not** the 6,080 actual Qwen+T36 inference observations currently being recorded. The old running script stores selected intent and exact-match/error flags, but not the full predicted slot/proposal/evidence context needed for training a genuine frozen-producer Task Head from its errors. That old process remains useful as a comparison benchmark, and its report can be analyzed later. **Do not pretend these contrasts were produced by the user's actual GPU model.** This work builds *an actual trainable synthetic research Verifier*, not yet independently verified real-world Q_task.

## Windows GitHub Desktop instructions

Keep the current Qwen/T36 process running in its original PowerShell window. In GitHub Desktop, after the new code is fetched, select \`v3\`, **Fetch origin** and **Pull origin**. These new scripts do not edit \`scripts/v3_synthetic_auto.py\` or \`artifacts/local/v3/synthetic/full-v2-001\`. If the running process still needs its source files, you may instead pull after it finishes; no rush, no new tests to run first.

In a **second** PowerShell in the repository, export the entire labelled synthetic training corpus in one command. This does NOT use Qwen/Whisper, does NOT load the GPU and can run while the NLU test is underway:

\`\`\`powershell
py -3.11 -m scripts.v3_verifier_synthetic_data --out artifacts/local/v3/verifier/data-v1
\`\`\`

Expected output directory:
\`\`\`text
artifacts/local/v3/verifier/data-v1/
  verifier_fit.jsonl                 2,560 original candidate rows (TRAIN)
  verifier_reserve.jsonl             1,120 original candidate rows (separate reserve, not train)
  model_select.jsonl                   640 original candidate rows (epoch selection)
  temperature_calibration.jsonl        640 original candidate rows (temperature fit)
  policy_tuning.jsonl                  640 original candidate rows (policy selection)
  final_test.jsonl                     480 original candidate rows (held out)
  MANIFEST.json                        row counts, task-label coverage, source hashes
\`\`\`
Do **not** confuse \`verifier_reserve\` with train or fit temperature on \`final_test\`. Original goal/label never enters text/numeric feature input.

### Next: actual full Q_sem/Q_task training (after the GPU is no longer occupied by Qwen)

Qwen is actively occupying CUDA now. Do not train another CUDA DistilBERT on the same GPU simultaneously unless you have independently checked spare GPU memory; it risks OOM and slower execution. Use your already working desktop Python environment; in a **new** PowerShell session:

\`\`\`powershell
$modelPython = (Get-Content "$env:LOCALAPPDATA\VoiceActionAssistant\runtime-location.json" -Raw | ConvertFrom-Json).python
& $modelPython -m scripts.v3_verifier_synthetic_train --data artifacts/local/v3/verifier/data-v1 --out artifacts/local/v3/verifier/dualhead-v1 --epochs 4 --batch-size 16 --device cuda
\`\`\`

The \`--base\` directory is optional if the saved Model Lab Verifier selection includes it (contains \`model.safetensors\`, \`encoder_config/\`, \`tokenizer/\`). If not, supply \`--base "D:\path\to\existing\verifier\release"\`. The **existing** original base model stays unchanged. For a CPU-only experiment select \`--device cpu\` instead; this avoids GPU contention but can be much slower. Do not run the train command twice against the same output directory: all training runs are write-once.

On completion:
\`\`\`text
artifacts/local/v3/verifier/dualhead-v1/
  model.safetensors                 NEW trained full dual-head weights
  tokenizer/                       copied from frozen base
  encoder_config/                   copied from frozen base
  RUN_INFO.json                     training run start, selected source
  FINAL_REPORT.json                 best epoch + untouched evaluation metrics
  verifier_reserve_raw_logits.jsonl
  temperature_calibration_raw_logits.jsonl
  policy_tuning_raw_logits.jsonl
  final_test_raw_logits.jsonl
\`\`\`
A failed training run has **no \`FINAL_REPORT.json\`**. Treat it as incomplete rather than silently using its weights.

### Then full research-only calibration (no manual scoring)

\`\`\`powershell
py -3.11 -m scripts.v3_verifier_synthetic_calibrate --trained artifacts/local/v3/verifier/dualhead-v1 --out artifacts/local/v3/verifier/calibration-v1
\`\`\`

Produces \`artifacts/local/v3/verifier/calibration-v1/SYNTHETIC_RESEARCH_REPORT.json\`.

## Scope and future product integration

- **Delivered in code:** whole-corpus synthetic dual-head data, joint neural head training, separate calibration/policy/heldout math, source integrity and no-execution guardrails.
- **Not yet performed on your PC:** real GPU training of this NEW checkpoint and its calibration. GitHub CI tests run **fixtures without real weights**.
- **Product integration remains next:** integrate trained Verifier with current \`DesktopDryRun\`/model selection, runtime proposal fingerprints, correct re-scoring after clarification and OS read-only evidence; never pass a synthetic \`Q_task\` as a real deployment-valid success probability.
- **Research limitations:** fixed synthetic templates can give overly optimistic held-out numbers. Genuine Windows task-confidence still requires representative original user goals and independent outcome checks; ChatGPT/algorithmic labels remain explicitly labeled as automatic, not human-gold. This does not prevent building a useful synthetic Verifier now.

Keep all \`artifacts/local/\` outputs ignored/private. Only code/tests/docs are committed to \`v3\`. No V2, \`main\` or old releases are changed.
