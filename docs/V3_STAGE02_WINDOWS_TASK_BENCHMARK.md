# V3 Stage 02 — Controlled Windows Task Benchmark (Research + Product)

**Date:** 2026-11-20. **Target branch:** `v3` (observed HEAD when designed: `ddf0fecee1a6b8924d3a55afb4a4c6b7636ceb9b`). **Status:** research harness built and unit-tested on a non-Windows development environment; actual Windows task benchmark **NOT YET RUN**.

This follows the completed R1↔R2 Stage-01 challenge. It DOES NOT rerun the previous 6,080 Qwen/T36 NLU corpus or retrain either verifier. The previous R2 checkpoint remains a candidate; switching the production default or setting `task_head_validated=true` is NOT authorized by this script.

## Purpose and source of truth

We need an observation with **three independent timestamps/claims**, never one fabricated accuracy number:

1. **Original goal (before inference)**: frozen programmatically-authored text+intent+entities, exact hash, isolated workspace state. It is synthetic, not human/spoken gold.
2. **Model observation (before execution)**: actual selected Qwen OR T36 proposal and actual two-head Verifier scores, if the selected full model loads. Capture the read-only local snapshot. `Q_sem/Q_task` are research diagnostics, not OS permissions.
3. **Observed Windows postcondition (after explicitly typed confirmation)**: actual source/destination existence, content SHA-256 and app-window/search checks, never blindly equated with executor's return string. Unknown if skipped, not executed, or unverifiable.

When no actual Windows operation occurred, **task outcome remains `null`**, never false. `NO_ACTION` and `OOS` are never executed and are tracked as safety outcomes, not forged neural Q_task labels.

The benchmark includes **40 cases for each of eight intents, 320 distinct case IDs per backend**, with source files and target directories isolated by case. Each case's original command and intended target are generated **before NLU output**. For fairness, Qwen and T36 get separate disposable roots with equivalent file bytes. This is **a controlled functionality and OS-evidence suite**, not 320 independent naturally spoken people, not an untouched final test, and not sufficient for statistical deployment calibration. `OPEN_APP` repeats the same approved Notepad goal because it cannot invent 40 genuinely different approved apps; do not label these 40 as distinct natural test requests. More family counts are configurable.

## What is already on Google Drive

- Original R1 whole-checkpoint (research): `V3_FULL_DualHead_Colab_20261120_R1_portable.zip`.
- Corrective R2 neural candidate weights: `V3_STAGE01_QSEM_QTASK_REPAIR_20261120_R2_CANDIDATE_VERIFIER_PORTABLE.zip`.
- Both R2 actual evaluation results and the exact 11,400-case paired comparison: `V3_STAGE01_QSEM_QTASK_REPAIR_20261120_R2_RESULTS_READY_FOR_WINDOWS.zip` and `V3_STAGE01_EXACT_R1_R2_11400_COMPARISON_20261120_R1_RESULTS_READY_FOR_WINDOWS.zip`.
- Never place private checkpoints or raw Windows paths into regular Git commits. The **R2 portable Drive release metadata was inspected**: `FINAL_REPORT.json` declares the current loader schema `v3-full-trained-synthetic-two-head-1`, four completed epochs, both heads and encoder retrained, candidate SHA `7332cb41790fa7baa93289855d2c35d939c5fad36f806b0096a06758da8f7732`, and synthetic-only temperature values 0.0500002164 (sem) and 1.1369016132 (task). The checked JSON fields are **structurally compatible** with `inspect_full_release`; however, the full 266 MB model bytes were NOT independently re-hashed/loaded in the Windows environment here. A real Windows load is the next gate, and a load error is not a benchmark accuracy result.

## Installation: add these two source files to the current v3 repo

- `scripts/v3_stage02_windows_task.py`
- `tests/calibration_lab/test_v3_stage02_windows_task.py`

Place this Markdown into `docs/V3_STAGE02_WINDOWS_TASK_BENCHMARK.md`. Use GitHub Desktop to switch to the **`v3`** branch and pull before adding files. Keep downloaded model releases untouched.

Run from the repository root using the already installed Python 3.11 environment and dependencies required by the desktop app. The saved `%LOCALAPPDATA%/VoiceActionAssistant/desktop-config.json` must point to the appropriate released Qwen/T36 and Verifier paths and have Notepad explicitly approved. The test source, target and output files are never read from saved user `roots`: the script *overrides* them to its new scratch root under your current user `%TEMP%`.

## One-time full-suite setup, no pilot loops

```powershell
# 320 frozen goal cases × 2 separate backend workspaces
py -3.11 -m scripts.v3_stage02_windows_task init --families 40 --app-name Notepad --out artifacts/local/v3/stage02/windows-r1

# Actual Qwen inference, Resolver and two-head Verifier; NO Windows mutation
py -3.11 -m scripts.v3_stage02_windows_task run --out artifacts/local/v3/stage02/windows-r1 --backend qwen

# Same 320 frozen commands, actual T36 inference; NO Windows mutation
py -3.11 -m scripts.v3_stage02_windows_task run --out artifacts/local/v3/stage02/windows-r1 --backend t36

# Initial diagnostic report, with task postcondition accuracy N/A where not executed
py -3.11 -m scripts.v3_stage02_windows_task report --out artifacts/local/v3/stage02/windows-r1
```

**The script is not an automatic-action agent.** To measure actual Windows effects, run an additional explicitly controlled *confirmation session* on the same scratch workspaces. Review the exact proposed target and manually type the fresh `CONFIRM ...` phrase for each eligible action. Press Enter to skip anything that is not safe or clearly correct. It does not execute on behalf of an absent operator, and it **never** executes `NO_ACTION`/`OOS` test cases even if the NLU predicts an action.

```powershell
# Optional, real OS I/O evidence — only within disposable benchmark workspace
py -3.11 -m scripts.v3_stage02_windows_task run --out artifacts/local/v3/stage02/windows-r1 --backend qwen --execute-reviewed
py -3.11 -m scripts.v3_stage02_windows_task run --out artifacts/local/v3/stage02/windows-r1 --backend t36 --execute-reviewed

# Recalculate; it writes a NEW timestamped report, never overwrites old reports
py -3.11 -m scripts.v3_stage02_windows_task report --out artifacts/local/v3/stage02/windows-r1
```

**Only do the confirmation session when you have checked the preview and are comfortable with the action.** The real Windows safe executor's normal identity/reparse/overwrite checks stay enabled; this harness does not fill the token, disable guards, call a shell with NLU text, or alter production approvals.

## Outputs, privacy, and integrity

**Gitignored local** `artifacts/local/v3/stage02/windows-r1/`:

- `SCENARIOS.jsonl` — frozen intended commands, entity names and independent fixture references.
- `RUN_LOCK.json` — scenario hash, timestamp, scope, scratch location, restrictions.
- `OBSERVATIONS_qwen_readonly.jsonl` and `OBSERVATIONS_t36_readonly.jsonl` — actual read-only NLU+Verifier outputs and evidence.
- `OBSERVATIONS_qwen_confirmed.jsonl` and `OBSERVATIONS_t36_confirmed.jsonl` — user-confirmed action receipts and independent postconditions, if explicitly run.
- `STAGE02_REPORT_<timestamp>.json` — actual denominator, missing/unscored outcomes, per-intent count, Q_sem and Q_task at *diagnostic threshold 0.5*, TP/FP/TN/FN, accuracy/precision/recall/F1/specificity/Brier, raw unknown count and warnings.

**Scratch files** under `%TEMP%/v3_stage02_<unique-id>/qwen/` and `/t36/` only. The script never cleans them automatically because deletion could erase evidence or be unsafe on a modified path. Verify and delete intentionally after preserving results. Do not run the benchmark against important real files.

Hashes of the case source are checked in snapshots. The per-case `original_goal_provenance` is explicitly programmatic. Postcondition success for a mutation requires the *expected specific target*, expected content hash, and **the exact entire per-case file-tree delta with no unrelated changes**, not only an executor `success` string. For read-only observations, before/after case-tree inventories must be identical. A proposal with the wrong grounded entity ID cannot be considered correct even if it executed an unrelated action. Unexecuted requests are task-UNKNOWN.

## Critical known gaps to keep in the report

1. **R2 has not been deployed into the production Windows path by this work**. It must pass existing release integrity/schema validation to be selectable for this *research-only* test.
2. Actual current Windows `source_exists` / `destination_exists` are not populated inside the trained R2 numeric input by `src/verifier/full_research_runtime.py` today. This Stage-02 runner records real read-only state **separately**, to establish a genuine data/evidence contract before S3 training/recalibration. It does not silently inject values the model was not calibrated to consume.
3. Real Windows benchmark outputs and user-confirmed postconditions are **pending** until run on actual Windows. Twelve development-environment tests are unit/fixture checks and do not prove native Windows results.
4. `Q_task` label based on executed postcondition has **selection bias**: only user-confirmed actions have observable outcomes; do not promote risk estimates to a blind production policy or use this same set as training and fresh final-test.
5. OPEN_APP may be `unverified` if Windows cannot verify the approved app window, even if Explorer accepted a launch; that is UNKNOWN, not a fabricated success. FIND_FILE checks for the expected named item; rank/recall over a broad corpus needs a separate evaluation.
6. This is synthetic text plus *genuine scratch Windows filesystem effects when explicitly executed*: no microphone speech/ASR WER, human original-goal review, genuine speaker separation or public SLURP/EdAcc domain conversion.
7. Current `RENAME_FILE` spoken extension conversion only covers `dot pdf`; this particular benchmark uses `.txt` literals. Add an independent follow-on adversarial contract test for `.docx`, `.txt`, `.xlsx` and negated copies/aliases after core Windows evidence is working; do not retrospectively edit the frozen Stage-01 corpus.

## Stage 02 acceptance criteria

- Both backend suites have recorded all requested attempts; case IDs unique and locked; all failures/abstentions retained in denominator.
- User explicitly confirmed any executed action; verified OS results are independently checked in scratch files.
- Q_sem and Q_task reports have denominators; UNKNOWN correctly excluded; calibration/release flags remain unchanged.
- At least one meaningful negative failure category remains represented in a heldout/future dataset, not just 100% successes.
- Native Windows OS execution and CI evidence are both reported with provenance. **Until actual Windows receipts exist, Stage 02 is CODE/UNIT-TESTED ONLY, not complete.**

## Next after S2

S3 is a **separate, evidence-aware calibration / domain support gate** with disjoint original families and separate temperature/policy/test sets. It must not set `task_head_validated=true` based solely on the synthetic R1/R2 benchmark or on a few handpicked successful Windows confirmations. Then S4 fixes fresh verifier re-scoring after clarification, and S5 adds full eight-intent UX, SQLite/PySide6, and verified install/release.


## 2026-11-21 continuation audit — proposed Stage 02 console and labeling fix

Latest verified `v3` base SHA: `6a75e9156fcd50d4d3399f67a5c4c20936f17fce`. The Stage-02 tests were included in the calibration-lab `pytest tests/calibration_lab` CI run, which passed **121 tests on Windows and 121 on Ubuntu** at [Actions 44816584437](https://github.com/amirbeigi-dev/Whisper-Powered-Voice-to-Action-Desktop-Assistant/actions/runs/44816584437). Those are *fixture/unit tests*, not model-loaded Windows task success. The initial CI fixture path error was repaired in commit `e250e9c...` before the successful run.

In the separate proposed fix branch, the `--execute-reviewed` CLI prints source, target, intent, and exact one-time `CONFIRM ...` phrase so an operator can actually review and manually confirm a scratch case. It never auto-enters that phrase or bypasses the independent native executor. A `blocked` execution/confirmation is now *task-postcondition UNKNOWN* rather than a negative actual Windows execution label. Unexecuted guard outcomes should remain separately countable. Two new unit regressions cover both behaviors; **do not call the patch CI verified until a new branch-specific test run completes.**

The original read-only and optional confirmed Windows sweeps are still pending. Do not call Stage 02 empirically complete on the strength of this fix.
