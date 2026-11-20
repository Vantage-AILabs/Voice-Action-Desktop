# V3 Stage 01 — Full Neural Verifier Benchmark (read-only; actual frozen weights)
2026-11-20 | Branch \`v3\`

## What this step adds — and what it does NOT claim

Completed and backed-up separately: 6,080 generated-text **NLU-only** cases (Qwen 3,040 + T36 3,040). The old observations archive omitted complete actual proposals, selected spans and Verifier logits; the full Colab-trained dual-head model was already trained and successfully used in a real spoken Windows OPEN_APP command. Do **not** repeat the 6,080-case benchmark, retrain either frozen NLU, or repeat five Colab Verifier epochs.

**Stage-01 runner:** \`scripts/v3_verifier_benchmark.py\`

1. Verify immutable original \`RUN_LOCK.json\`, \`observations.jsonl\`, \`FINAL_REPORT.json\` by hash and all counts; verify frozen Synthetic Desktop V2 source manifest.
2. \`select\`: select a bounded, reproducible, backend-PAIRED, original-family-disjoint **diagnostic** subset from \`verifier_reserve\` only. Both NLU backends receive the same selected text. A family is chosen once. Keep \`family_sample_diagnostic\` separate from \`known_nlu_errors_enriched\` to avoid silently turning hard-example rates into population accuracy. The variant within each family is error-prioritized; **even the family sample is diagnostic, NOT unbiased external real-world accuracy**. The untouched \`final_test\` partition is not used for selection or new threshold fitting.
3. \`run\`: verify that *existing local Qwen + T36 release hashes exactly match the prior 6,080 run*; inspect and hash-lock the full two-head Verifier checkpoint. Run ONLY the selected cases through the actual local NLU+Resolver and actual full neural Verifier, with \`DesktopDryRun\` (NO Windows executor, NO real audio).
4. Retain the complete **actual** NLU+Resolver+Verifier observation envelope; selected parser spans, full ActionProposal and entity resolutions; feature evidence and **exact 12 values + 12 missing flags from the same extractor the neural model uses**, raw semantic/task logits, calibrated synthetic research scores, model and calibration hashes, initial read-only policy status, source case family, execution status. Generate semantic synthetic proxy from frozen generated text and task proxy only for five eligible intents from synthetic reference + fictional virtual registry. For FIND_FILE, NO_ACTION and OOS, Task proxy is **unknown**, not assumed 0; unsupported neural scores remain null/abstained.
5. Report scored-case metric denominators separately for each backend and sampling stratum: accuracy/precision/recall/F1, false-accepts, accepted risk, Brier/NLL/ECE and score coverage/abstentions. Use PRESELECTED SYNTHETIC thresholds only (sem 0.9, task 0.5), NEVER retune on these cases. Results cannot set \`task_head_validated=true\` or authorize an OS action. No artificial original task intention is fed into Verifier input features.

**This is a genuine NLU-model and full neural Verifier inference benchmark on generated text**, NOT independent original human Task gold, a real-Windows task outcome, proven deployment calibration or a second trained model. Its value is identifying missing evidence, actual mistakes, unsupported intents, numerical feature masks and full producer traces *without repeating the expensive full corpus.*

## Run on user's Windows source checkout (not old installed EXE)

Keep your original archive and backup intact. In GitHub Desktop switch to \`v3\`, **Fetch origin → Pull origin**. Open PowerShell **in the repository root**.

**Step A (no GPU, no model inference):**
\`\`\`powershell
py -3.11 -m scripts.v3_verifier_benchmark select --archive artifacts/local/v3/synthetic/full-v2-001 --out artifacts/local/v3/verifier/benchmark-s1-selection
\`\`\`
Default per intent: 6 diagnostic families plus up to 4 known-error families, across 8 intents; **up to 80 unique selected cases per backend** (~160 total selected model text calls), rather than 6,080. Some intents lack qualifying old errors, so actual count may be lower. Selection itself is instantaneous relative to model inference.

Outputs (private ignored folder):
\`\`\`text
artifacts/local/v3/verifier/benchmark-s1-selection/
  SELECTION_LOCK.json
  SELECTION.jsonl
\`\`\`

**Step B (run actual current frozen models & 2 heads):**
\`\`\`powershell
$modelPython = (Get-Content "$env:LOCALAPPDATA\VoiceActionAssistant\runtime-location.json" -Raw | ConvertFrom-Json).python
& $modelPython -m scripts.v3_verifier_benchmark run --archive artifacts/local/v3/synthetic/full-v2-001 --selection artifacts/local/v3/verifier/benchmark-s1-selection --out artifacts/local/v3/verifier/benchmark-s1-run
\`\`\`

**Important:** This does create a NEW, MUCH SMALLER, purpose-built Verifier inference study using the existing model weights because the old 6,080 archive does **not contain the proposal/feature fields necessary to compute or reproduce two-head neural scores**. It does NOT repeat the full old batch or retrain the models. If Qwen requires GPU, use its existing saved CUDA selection; the Verifier can stay CPU. The loader checks model/checkpoint SHA. Running both may require free RAM/VRAM but no new Colab training.

If the process stops midway, resume with the SAME \`--archive\`, \`--selection\`, \`--out\`, plus \`--resume\`, without deleting completed rows:
\`\`\`powershell
& $modelPython -m scripts.v3_verifier_benchmark run --archive artifacts/local/v3/synthetic/full-v2-001 --selection artifacts/local/v3/verifier/benchmark-s1-selection --out artifacts/local/v3/verifier/benchmark-s1-run --resume
\`\`\`

Outputs, created only on local full completion:
\`\`\`text
artifacts/local/v3/verifier/benchmark-s1-run/
  RUN_LOCK.json
  CASES.jsonl
  FINAL_REPORT.json
\`\`\`

\`CASES.jsonl\` contains the full real selected **model proposals**, raw Verifier logits, Q_sem/Q_task and numeric feature masks; keep it private. \`FINAL_REPORT.json\` is emitted only after every selected case has a row. A model unavailable/abstaining case still has a truthful row and counts against coverage rather than silently disappearing.

**Please send both \`CASES.jsonl\` and \`FINAL_REPORT.json\`** after completion (a ZIP/RAR of the folder works), keeping personal Windows data out of the research archive. We will inspect whether Q_sem or Q_task actually detect Qwen/T36 NLU mistakes. If it is weak, document failure mode before optional targeted new training. The missing task validation gate cannot be met by this synthetic-only phase.

## Stage-01 completion and Stage-02 dependency

- **Source-code implementation + CI fixtures:** achieved only after Windows/Linux workflow passes.
- **Real selected model/Verifier runtime run:** needs operator's saved local weights; NOT executed remotely or in CI.
- **Full Stage-01 research gate:** review the operator's \`CASES.jsonl\`, labels/provenance, score coverage, backend/intent breakdown, and identify which sample gaps require independent *Windows* task ground truth; no claim of calibrated live task deployment.
- Stage 02 then creates disposable Windows fixtures, binds independent original goals, snapshots and deterministic postcondition oracles. Only that plus separate human/natural evaluation can support real Task-head calibration/promotion. Do not confuse one actual Windows Notepad success with a validated Task probability.

This process is aligned with the original 10-stage Master Plan and the parallel Product P2 policy/re-scoring work; neither branch requires changing or reinstalling the current Windows app before the research runner completes.
