# R3 — FIND_FILE semantic Verifier extension (research-only)

## Motivation
The current R2 FULL dual-head verifier is intentionally trained/scored for exactly five intents:
OPEN_APP, COPY_FILE, MOVE_FILE, RENAME_FILE, CREATE_FOLDER. FIND_FILE is recognized by
the NLU and handled structurally by the product, but receives no neural Q_sem/Q_task.
NO_ACTION and OOS remain safety/abstain intents and must not receive executable Task success labels.

## Experimental training (Colab notebook)

Notebook: `R3_FIND_FILE_EXTENSION_FROM_R2_Colab.ipynb` (prepared separately for
upload/open in Colab). The training notebook is self-contained: it does not need
private GitHub checkout or token. Input assets are in the operator's authenticated
My Drive:
`Whisper-Powered-Voice-to-Action-Desktop-Assistant/02-experiments/verifier/02-runs/V3_STAGE01_QSEM_QTASK_REPAIR_20261120_R2/`.

R2 model SHA256:
`7332cb41790fa7baa93289855d2c35d939c5fad36f806b0096a06758da8f7732`.
R2 training corpus SHA256:
`36dfc35fb47c1aeb44b98e3289beadcfa9481908465582c18a18c77df0277d1c`.

- R3 starts from the **entire R2** model.safetensors and updates encoder + both heads.
- Synthetic FIND_FILE semantic pairs are generated with right/wrong query and negated-decoy cases.
  Candidate query must appear in the observed text; no artificial gold/prediction leakage.
- For FIND_FILE, **all task labels remain UNKNOWN**, as no verified search results
  are observed. Only Q_sem is supervised on FIND_FILE, never a fabricated Q_task.
- Old R2 verifier_fit families are replayed during training to reduce forgetting.
  Split boundaries are preserved; new FIND_FILE families are split-disjoint.
- Epoch selection on model_select only; separate temperature calibration and
  synthetic reserve comparisons; experimental candidate is never auto-promoted.
- The notebook produces a write-once R3 folder and two ZIPs: a small
  `R3_RESULTS_READY_FOR_WINDOWS.zip` for review and large
  `R3_CANDIDATE_VERIFIER_PORTABLE.zip` for later Windows testing.

## Windows runtime behavior on this branch (no weight changes)

- Legacy R2: **unchanged** — FIND_FILE remains non-scoring.
- An R3 candidate advertises `find_file_semantic_trained=true` in FINAL_REPORT.json
  and carries `FIND_FILE_SCOPE.json` with a matching dataset manifest SHA.
- The Full Verifier's read-only release validation requires
  `FIND_FILE_SCOPE.json.semantic_eligible=true`,
  `task_eligible=false` and production execution disabled.
- Only then does the scorer accept **a bound, structurally valid FIND_FILE Query**
  and return `Q_sem`; `Q_task` is hard-masked to null.
- Existing V3.3 pipeline treats missing Task evidence as a review/abstain signal.
  All local workspace checks and human confirmation requirements remain unchanged.

## Acceptance checklist

1. Run R3 Colab training and inspect `EVALUATION_REPORT.json`: compare FIND_FILE
   synthetic F1 (R2 baseline vs R3 candidate), plus **per-head and per-intent**
   regressions on all old five intents.
2. Verify checkpoint hash, encoder and head changes, fresh load logits, separation of
   training/select/calibration/holdout families and no trained FIND_FILE y_task labels.
3. Validate Windows R3 release inspection and ensure original R2 support remains unchanged.
4. On a **new** frozen Stage02 research run, record Qwen/T36/Verifier R3 observations.
   Existing R2 640 observations are immutable and remain an R2 baseline.
5. Require independently verified FIND_FILE search results before adding any task-success
   label or using Q_task for FIND_FILE.
6. **Never** interpret synthetic-calibrated model output as OS execution authority.

Current state: notebook authored and synthetic-data preparation smoke-tested; **R3 GPU
weights have not yet been trained, so R3 empirical metrics are not claimed**.


## Actual R3 Colab result received 2026-11-21 — NEEDS_REPAIR (not promoted)

The operator returned `R3_RESULTS_READY_FOR_WINDOWS.zip` (sanitized summary only).
This package does NOT contain neural weights, so it validates metadata consistency
but does not independently verify the `model.safetensors` contents.

- Baseline R2 SHA: `7332cb41790fa7baa93289855d2c35d939c5fad36f806b0096a06758da8f7732`.
- Candidate R3 reported SHA: `07b44d53c802d39e7509af2269fffe62b12122e45433462b4a8a8061b6ace463`.
- Selected checkpoint epoch: **2/4** (selection BCE 1.2588 vs epoch1 1.9270).
- Synthetic holdout FIND_FILE Q_sem F1: **R2 0.5505 -> R3 1.0000** (n=600).
- Synthetic holdout COPY_FILE Q_sem F1: **R2 0.9645 -> R3 0.7762** (n=560);
  recall 0.9314 -> 0.6343, false negatives 24 -> 128.
- Synthetic holdout COPY_FILE Q_task F1: **R2 0.9492 -> R3 0.7536** (n=490);
  recall 0.9333 -> 0.6190, false negatives 14 -> 80.
- NO FIND_FILE Q_task labels; outcome remains `UNKNOWN` until verified search results.
- Notebook's reported gate: **NEEDS_REPAIR**. It must NOT load as the
  R3 Windows release; code inspection requires `RESEARCH_CANDIDATE_REVIEW`.
- Synthetic templated FIND_FILE 1.0000 is not evidence of real-user generalization.

Suggested one targeted R3.1 repair from the ORIGINAL R2 weights (not from failed R3):
rehearse all original 400 fit families (10,240 rows) rather than just 180;
reduce the new FIND_FILE loss dominance; consider frozen-R2 distillation on
original intents and freeze old Task head at first; require a per-intent
COPY_FILE semantic/task non-regression gate on unchanged holdout.
Keep R3 results and R2 Stage02 observation files immutable.
