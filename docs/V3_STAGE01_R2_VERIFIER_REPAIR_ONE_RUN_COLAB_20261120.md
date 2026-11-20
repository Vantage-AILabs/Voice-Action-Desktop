# Stage 01 — R2 Targeted Q_sem + Q_task Neural Verifier Repair (single Colab run)

**2026-11-20 — STATUS: one-click corrective training notebook CREATED, source/dataset/reporting tested locally, uploaded and verified in Google Drive. ACTUAL GPU fine-tuning NOT YET RUN.** The 6,080 full-pipeline Qwen/T36 study and the complete 11,400/9,500 standalone R1 Challenge are immutable; do not repeat them.

## Operator link

- [Open one-run R2 Notebook in Google Colab](https://colab.research.google.com/drive/1VTH7MXgefClAHdSttr8jgoc4WPR8Ez0G)
- [Verified Drive file](https://drive.google.com/file/d/1VTH7MXgefClAHdSttr8jgoc4WPR8Ez0G/view)
- Located in \`MyDrive/Colab Notebooks/V3_STAGE01_ONE_RUN_QSEM_QTASK_CORRECTIVE_TRAINING_20261120.ipynb\`
- Notebook SHA256: \`6000a63f130c059e3620f55beae4ea7b5c97a633ce543f6854c8e76c8957a041\`
- Embedded data-code SHA256: \`30389e489ad1942bc9d9ee52a73a9225029357b6036e1c5f63b77464a7bd85db\`
- Embedded GPU trainer SHA256: \`f03cb931e62448045f0e7d450f6291017bd34d8181b9d77c8a9e597778cd5961\`

Open Notebook, choose GPU T4/L4/A100, **Runtime → Run all**. No GitHub token, Qwen, T36, Whisper, OS mutations or user workspace access. Model release and Challenge zip exist in verified Google Drive.

## Input evidence

Original complete frozen dual-head checkpoint SHA256: \`f8a641248eeb68946bccbb041a1840801edc0785def40e360120a4623b7d4a33\`.

Challenge source artifacts:
- \`02-experiments/verifier/02-runs/V3_STAGE01_STANDALONE_NEURAL_CHALLENGE_20261120_R1_RESULTS_READY_FOR_WINDOWS.zip\`.
- Exactly 11,400 generated cases, 9,500 previously scored neural, 1,900 malformed Guard-only.
- Source \`CHALLENGE_CASES.jsonl\` SHA256: \`3eedd0ff8796b8ed2dac3d79369e423200ec8722990e833b07f9d59046e9ad0b\`.
- Neural R1 results SHA256: \`e2c391f6c4d524524343c015b3b74f214defe10552a7341bb5120dd4e31cf338\`.

The user explicitly wants ONE serious repair, not a succession of dozens of miniature tests.

## Three actual repair targets

1. **Negation / wrong entity**: pair the *same observed text* with a valid right proposal and a valid-but-wrong entity proposal. Train both semantic and task heads with weighted binary classification and a positive-vs-negative pairwise ranking margin; use controlled negated decoy formats. This fixes structural-Guard-passing negatives, previously 94/150 Q_sem and 134/150 Q_task false-accepted on synthetic final.
2. **Incorrect Q_task label/observation contract**: A hypothetical ASR-inserted "Do not" request does NOT contain the invisible original intent. The operational task target is correctness relative to **observed** request, so an action contradicting "Do not" gets y_task=0 rather than 1. An absent OS resource with missing evidence gets **y_task=UNKNOWN**, excluded from supervised task loss/calibration (not guessed to be 0). Simulated visible \`source_exists=0\` or \`destination_exists=0\` gets y_task=0. Q_sem remains text semantic alignment. This changes target definition; pre-R2 and R2 Q_task accuracies across different label contracts are not directly comparable without recomputing on the same corrected label set.
3. **Corrective full-model fine-tuning**: start from already-trained R1 weights, jointly train the DistilBERT encoder, Q_sem head and Q_task head, 4 predeclared epochs; choose BEST on \`model_select\`, not old R1 \`final_test\`. Separate Temperature calibration/policy thresholds and clean new evaluation. No model/base/NLU training restart.

## Dataset/source quality and scale

Locally generated/validated from exact uploaded R1 Challenge:
- 10,240 curated \`verifier_fit\` training rows, balanced labels and same-text counterfactual pairs.
- 1,360 \`model_select\`, 1,360 \`temperature_calibration\`, 1,360 \`policy_tuning\`, 2,380 \`verifier_reserve\` and 1,020 **previously inspected** original final-test rows.
- **4,080** NEW synthetic holdout cases from **300 original family-disjoint generated goals**, intentionally new name inventory and phrase templates, containing paired decoys, explicit negations, visible virtual resource failures, and unknown-resource cases. Fresh synthetic from generator, NOT natural-human or independently observed OS.
- 21,800 total corrected/evaluation rows, of which **only verifier_fit** trains model weights.
- Training pairs have 24 numerical entries in ORIGINAL feature order, exact text-pair tokenization, original neural architecture. Unknown \`y_task\` is never coerced to a negative.
- Baseline original checkpoint and corrected R2 are both tested on identical fresh cases. Original five intents remain in scope: OPEN_APP/COPY_FILE/MOVE_FILE/RENAME_FILE/CREATE_FOLDER. FIND_FILE/NO_ACTION/OOS are separately handled by existing Product rules.

## Training algorithm and independent evaluation

- 4 epochs selected before any new holdout model evaluation, base full checkpoint preserved read-only.
- Binary cross-entropy for both heads, weighted classes, + same-text positive/negative pair ranking, numeric evidence.
- Encoder LR 9e-6, head LR 7e-5, microbatch 16, gradient accumulation 2; fp16 CUDA, per-epoch epoch/ETA, save BEST checkpoint and last checkpoint+optimizer+RNG for resumability.
- Best epoch selected only on model_selection BCE.
- Temperature optimized on temperature_calibration; threshold chosen on policy_tuning with predeclared maximum synthetic false-accept risk 5% and minimum coverage 10%.
- Once-only repaired neural evaluations on **new synthetic holdout**, original previously inspected final, and verifier_reserve; baseline full checkpoint measured once on NEW holdout for fair comparison. Results separated by intent/scenario with TP/FP/TN/FN, Accuracy, F1, Specificity, Coverage, Brier, ECE, false-accept risk. Malformed Guard-only negatives are not counted as successful neural rejection.
- Gate PASS_SYNTHETIC vs NEEDS_REPAIR is computed, not predeclared successful; if it fails, retain experimental candidate (do not promote by mere calibration).

## Drive outputs

Under:
\`\`\`text
MyDrive/Whisper-Powered-Voice-to-Action-Desktop-Assistant/02-experiments/verifier/02-runs/
  V3_STAGE01_QSEM_QTASK_REPAIR_20261120_R2/
    RUN_LOCK.json
    DATA_MANIFEST.json
    R2_CORRECTED_CASES.jsonl
    training_history.json
    model.safetensors                 # new selected candidate; original R1 unchanged
    resume_last.safetensors
    resume_optimizer.pt
    BASELINE_FRESH_HOLDOUT_LOGITS.jsonl
    BASELINE_EVAL.json
    R2_*_LOGITS.jsonl
    EVALUATION_REPORT.json
    SUMMARY.md
    PORTABLE_REPAIRED_VERIFIER_R2/
      model.safetensors
      tokenizer/
      encoder_config/
      FINAL_REPORT.json
      TRAINING_COMPLETE.json
      TWO_HEAD_RELOAD_VERIFIED.json
      SYNTHETIC_CALIBRATION_ONLY.json
      README_RESEARCH_ONLY.md
  V3_STAGE01_QSEM_QTASK_REPAIR_20261120_R2_RESULTS_READY_FOR_WINDOWS.zip
  V3_STAGE01_QSEM_QTASK_REPAIR_20261120_R2_CANDIDATE_VERIFIER_PORTABLE.zip
\`\`\`

**Send the smaller RESULTS_READY_FOR_WINDOWS.zip** back for review; keep candidate portable zip in Drive until the synthetic gate is checked and Windows integration decides which release to use. After passing, preserve research results in \`artifacts/local/v3/verifier/stage01-r2-repair/\` on Windows; this directory is ignored by Git, and only aggregate evidence+hashes should be committed to \`docs/\`.

### Known gap intentionally not hidden
Training includes **simulated** source/destination file-existence evidence; current Windows verifier scorer does not get independently trusted real existence values, and it MUST NOT fabricate them. Q_task remains **enabled**, independent of Synthetic status, but a score alone never certifies OS success or bypasses explicit Windows safety checks/confirmation. Stage02 must bind trusted OS evidence before treating Task-head output as real-world task probability. Do not equate PASS_SYNTHETIC with Windows deployment validation.

## Local authoring/test evidence (NOT trained model results)

- Notebook JSON schema + every code cell compile PASSED.
- Generated **all 21,800** corrected rows, verified family separation, all input 24 features, four original scene types and unknown Task labels PASSED.
- R2 full training batching/pair grouping/loss with torch CPU fixtures PASSED (actual frozen weights not yet trained).
- Simulated logits used **only** to test report/calibration/ZIP assembly, NOT to claim actual Q_sem/Q_task improvements.
- Both original R1 ZIPs are still unchanged.
