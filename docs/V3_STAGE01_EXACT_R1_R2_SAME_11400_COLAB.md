# Stage 01 — Exact original R1 11,400-case replay on R2 checkpoint

**2026-11-20 STATUS: notebook delivered and verified in user's Google Drive; R2 inference has not run yet. No new R2 metrics are claimed.**

[Open single-run Colab notebook](https://colab.research.google.com/drive/1O2GJtUVQZFPOmqXMXwOlaUuzfKj33Ceo) · [Verified Drive notebook](https://drive.google.com/file/d/1O2GJtUVQZFPOmqXMXwOlaUuzfKj33Ceo/view)

- Drive path: \`MyDrive/Colab Notebooks/V3_STAGE01_EXACT_R1_R2_SAME_11400_CHALLENGE_20261120.ipynb\`
- Notebook SHA256 \`2c4148d3b6d9bc52e9de118e45bf93dbb469a2580c63e985d804815a9c9541aa\`. JSON format and every Python cell syntax validated; archived baseline and report assembly were tested with deliberately identical fake R2 logits **without claiming these are model results**.
- R1 source original \`CHALLENGE_CASES.jsonl\` SHA256: \`3eedd0ff8796b8ed2dac3d79369e423200ec8722990e833b07f9d59046e9ad0b\`. 11,400 original cases = 9,500 **neural-eligible** and 1,900 **malformed guard-only**.
- Original R1 checkpoint SHA256 \`f8a641248eeb68946bccbb041a1840801edc0785def40e360120a4623b7d4a33\`. Its 9,500 saved raw logits and calculated probabilities are cached and re-used, not recomputed.
- Candidate R2 checkpoint SHA256 \`7332cb41790fa7baa93289855d2c35d939c5fad36f806b0096a06758da8f7732\`. Notebook will cryptographically verify this hash *inside* the already trained R2 Portable ZIP. Reuse tokenizer, paired input and exact 24 numeric features as original R1 scorer, no data alteration or new inference from Qwen/T36.
- Inputs are already in Drive \`02-experiments/verifier/02-runs/\`: \`V3_STAGE01_STANDALONE_NEURAL_CHALLENGE_20261120_R1_RESULTS_READY_FOR_WINDOWS.zip\`, \`V3_STAGE01_QSEM_QTASK_REPAIR_20261120_R2_RESULTS_READY_FOR_WINDOWS.zip\`, and \`V3_STAGE01_QSEM_QTASK_REPAIR_20261120_R2_CANDIDATE_VERIFIER_PORTABLE.zip\`.
- No GitHub token or training, no OS actions.

## Strict apples-to-apples reporting
The primary comparison uses **the same unchanged original R1 9,500 inputs**, original **R1 labels**, the **same original R1 calibrated temperature** (Q_sem \`6.2631090085372705\`, Q_task \`1.5273146488340268\`) and the same **R1 thresholds** (Q_sem \`0.9\`, Q_task \`0.5\`) applied to both R1 raw logits and new R2 raw logits. So the measured difference is attributable to model weights on the exact same fixed evaluation protocol. The other 1,900 invalid candidates retain identical Guard-only outcomes; they **must not** be falsely counted as neural negatives.

Outputs: per head and split/intent/scenario/variant TP/FP/TN/FN, Accuracy/Precision/Recall/F1/Specificity, raw false accept counts and risk among accepted, Coverage, Brier, ECE10, NLL, and per-case paired upgrades/regressions. Outputs include charts, CSV, report, and the 9,500 R2 logits.

Two transparent secondary assessments:
1. **Corrected task gold**, with \`asr_negation_error\` action negative against observed \"Do not\" (formerly labeled task-positive against inaccessible hidden original intention), and \`task_failure_unobservable\` task label UNKNOWN (excluded from task metric). Identical *inputs* and R1-vs-R2 comparison preserved. New corrected task score denominator is 7,980 not 9,500. Original semantic labels stay unchanged.
2. Separately compare **release-native temperatures and thresholds**, clearly NOT the same as strict protocol. Do not attribute calibration-only gains to retrained weights.

**Interpretation boundaries:** Original R1 \`verifier_fit\` source families contributed to R2 corrective training; all-split aggregate is not a clean held-out estimate. \`final_test\` is the original previously inspected family partition (synthetic, not unseen human). An exact same-case paired replay shows progress vs old benchmark but is not independent Windows outcome validation. Use the fresh 4,080-case R2 test for complementary, partially disjoint coverage. Synthetic file existence features in Challenge are not equivalent to trusted Windows file-system evidence.

## Running and output
1. Open linked Colab notebook.
2. Runtime → Change runtime type → GPU T4/L4/A100.
3. Runtime → Run all. The notebook stores completed R2 logits in Drive **per 64-case batch**, prints percent/processing rate/estimated time, and resumes from recorded \`case_id\` after interruption.
4. At completion, receive **one ZIP**:
\`\`\`text
MyDrive/Whisper-Powered-Voice-to-Action-Desktop-Assistant/02-experiments/verifier/02-runs/
  V3_STAGE01_EXACT_R1_R2_11400_COMPARISON_20261120_R1_RESULTS_READY_FOR_WINDOWS.zip
\`\`\`
Inside: \`RUN_LOCK.json\`, \`R2_ON_EXACT_R1_NEURAL_CASES.jsonl\`, \`COMPARISON_REPORT.json\`, \`METRIC_COMPARISON.csv\`, \`SUMMARY.md\`, \`PAIRED_CASE_CHANGES.jsonl\`, two bar plots.

Import ZIP to ignored private local repo directory \`artifacts/local/v3/verifier/stage01-exact-r1-r2-11400/\`. Upload ZIP back here for actual R2-vs-R1 audit before claiming results or closing Stage 01. Do not overwrite original R1 or R2 results.

**Local pre-delivery tests:** exact R1 dataset unique IDs 11,400, frozen R1 logits 9,500, manifest/checkpoint/provenance, sigmoid-temperatures match cached probabilities. Full comparison and plotting/CSV/zip tested via R2 logits set intentionally equal to R1 logits: every calculated delta was exactly zero, with correctly reported fixed R1 final-test confusion matrices. This was *unit testing*, NOT execution of the newly trained R2 model.
