# V3 Stage 01 — FULL 6,080 paired Full Neural Verifier Benchmark (2026-11-20)

**LATEST OPERATOR DECISION:** Run a COMPLETE evaluation, NOT a few 10/80-case pilots. Existing synthetic task labels are acceptable as the declared research source. Do not disable trained neural Q_task merely because calibration is synthetic. Keep the meaning of deployment-validation status truthful. The earlier <=80-case diagnostic path is superseded for the requested full experiment, but old reports and model weights remain intact.

## Already finished (do not retrain)

- Existing frozen **6,080 NLU-only** local predictions are complete and separately backed up, with \`RUN_LOCK.json\`, \`observations.jsonl\`, \`FINAL_REPORT.json\`. They contain *no full selected proposal/Verifier logits*.
- Full Verifier Encoder + **both** Semantic/Task heads genuinely trained in Colab for 5 epochs, selected epoch 2, reloaded exactly; full model SHA256 \`f8a641248eeb68946bccbb041a1840801edc0785def40e360120a4623b7d4a33\`.
- Spoken OPEN_APP test showed both heads active in Windows and Notepad opened with verified postcondition.

## Full benchmark: exactly what will run

- ALL **1,520 generated original goal families**, BOTH text variants of each = **3,040 texts**.
- BOTH selected pre-existing frozen NLU models, Qwen and T36, on EVERY one of those texts = **6,080 NEW inference observations** with full NLU proposals and the actual full-neural Verifier.
- The old NLU archive remains **read-only and is never rewritten**. A new 6,080 call pass is necessary because its old outputs lacked full proposals; this DOES repeat the NLU computation (but also runs Verifier), and may be resource-intensive. There is **NO new training** and **NO Windows execution**.
- Each split is preserved exactly: \`verifier_fit\`, \`verifier_reserve\`, \`model_select\`, \`temperature_calibration\`, \`policy_tuning\`, \`final_test\`. Show each split separately in the report; **do not represent fit results as independent held-out test**. No calibration or threshold optimization based on \`final_test\`.
- Synthetic oracle comparison fields are \`synthetic_y_sem_proxy\` and \`synthetic_y_task_proxy\` with NULL when a task outcome is unproven. y_task is not guessed for FIND_FILE/NO_ACTION/OOS. No human-original goals or real voice are fabricated.
- For every selected complete result record: observed text, actual selected backend output, typed NLU spans and Entity Resolver evidence, complete ActionProposal and fingerprint, exact 12 numerical inputs + 12 missing flags, both raw head logits and calibrated Q_sem/Q_task, source family & split, model/calibration SHA, abstention status. No personal OS file mutations.
- Synthetic training/evaluation is a VALID, valuable domain to measure. **Operational enabled status** \`task_head_enabled=true\` and \`validation_scope=synthetic_full_colab_v3_both_heads\` are distinct from deployment-wide success claims. The legacy \`task_head_validated=false\` is **not an ON/OFF switch** and never disables the actual neural head; it means the deployment-grade validation standard hasn't been met. Product GUI explicitly displays Q_task enabled. Operator may use Q_task for review/clarification recommendation, not permission to bypass trusted OS preflight/confirmation.

## Required Windows commands (ONE FULL batch, no small pilot)

1. Select the \`v3\` branch in GitHub Desktop → **Fetch Origin → Pull Origin**. Open PowerShell in the repo's top-level directory. Leave saved Qwen/T36/Verifier paths selected in Model Lab.
2. Freeze the **whole** corpus into a separate fresh private folder:

\`\`\`powershell
$modelPython = (Get-Content "$env:LOCALAPPDATA\VoiceActionAssistant\runtime-location.json" -Raw | ConvertFrom-Json).python

& $modelPython -m scripts.v3_verifier_benchmark select --archive artifacts/local/v3/synthetic/full-v2-001 --out artifacts/local/v3/verifier/benchmark-full-v1-selection --full-corpus
\`\`\`

Expected selection: **3,040 paired texts, 1,520 source families, 6,080 full-neural evaluations planned**. This selection step itself uses no GPU.

3. Run all 6,080 full neural observations into a new folder:

\`\`\`powershell
& $modelPython -m scripts.v3_verifier_benchmark run --archive artifacts/local/v3/synthetic/full-v2-001 --selection artifacts/local/v3/verifier/benchmark-full-v1-selection --out artifacts/local/v3/verifier/benchmark-full-v1
\`\`\`

The Qwen backend will use its existing CUDA installation; the trained Verifier may be set to CPU in saved Model Lab to avoid GPU conflicts. Long batch runs have per-case flush and write-ahead-style resume. **Do not start a duplicate process alongside an existing one.**

If interrupted (and ONLY if incomplete), restart with identical flags + \`--resume\`:

\`\`\`powershell
& $modelPython -m scripts.v3_verifier_benchmark run --archive artifacts/local/v3/synthetic/full-v2-001 --selection artifacts/local/v3/verifier/benchmark-full-v1-selection --out artifacts/local/v3/verifier/benchmark-full-v1 --resume
\`\`\`

Private output:
\`\`\`text
artifacts/local/v3/verifier/benchmark-full-v1-selection/
  SELECTION_LOCK.json
  SELECTION.jsonl

artifacts/local/v3/verifier/benchmark-full-v1/
  RUN_LOCK.json
  CASES.jsonl
  FINAL_REPORT.json    # present ONLY if complete
\`\`\`

Send \`FINAL_REPORT.json\` plus \`CASES.jsonl\` (ZIP/RAR okay). **Do NOT delete or edit either original 6,080 NLU backup or new full benchmark.**

## Exit criteria for Stage 01

1. All **6,080 new model+Verifier observations** are saved and hash-locked, no missing cases, with full proposal provenance and actual logits where supported; no OS action.
2. Separate metrics for Qwen/T36 and for each frozen split/intent: semantic/task Accuracy, Precision/Recall/F1, Brier/NLL/ECE, coverage, abstentions and accepted false positives, using the previously fixed synthetic thresholds.
3. Transparent support bounds: full Verifier currently scores five executable intents. FIND_FILE/NO_ACTION/OOS and unresolved proposals must report abstention/unknown task labels; no fabricated 0/1 answers.
4. Review errors (particularly RENAME_FILE canonicalization and T36 unavailable output), lock a complete synthetic research report and go to Stage 02 Controlled Windows Task Benchmark. Stage 02 is separate from full synthetic Verifier evaluation.

The currently connected Windows Assistant may use Q_task NOW as an active **synthetic-calibrated review signal**; it does not need to wait for natural-human data to compute a score. Hard checks and exact confirmation are not conditional on confidence.
