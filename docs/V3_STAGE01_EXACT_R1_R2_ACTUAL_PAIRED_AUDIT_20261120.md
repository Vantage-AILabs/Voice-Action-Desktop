# V3 Stage 01 — EXACT R1 vs R2 same-11,400 Challenge: actual results audit

**Run:** 2026-11-20 | **Source uploaded:** \`V3_STAGE01_EXACT_R1_R2_11400_COMPARISON_20261120_R1_RESULTS_READY_FOR_WINDOWS.zip\` | **ZIP SHA-256:** \`8f445b070a638fbca9669246bb95d4e3b57da7620f37e96a0452337af31e245f\`.

## Audit evidence

- CRC of 8 archive members PASS; complete \`RUN_LOCK.json\`, \`COMPARISON_REPORT.json\`, \`SUMMARY.md\`, \`METRIC_COMPARISON.csv\`, 2 charts, 9,500 \`R2_ON_EXACT_R1_NEURAL_CASES.jsonl\` predictions and 9,500 \`PAIRED_CASE_CHANGES.jsonl\`.
- Compared with the actual original R1 ZIP from the conversation: source 11,400 cases SHA \`3eedd0ff8796b8ed2dac3d79369e423200ec8722990e833b07f9d59046e9ad0b\`, original R1 predictions SHA \`e2c391f6c4d524524343c015b3b74f214defe10552a7341bb5120dd4e31cf338\`, and entire R1 archive SHA match RUN_LOCK.
- 9,500 unique R2 IDs = exact same 9,500 R1 neural IDs = 9,500 paired-output IDs, no extra/missing cases. 1,900 original structurally invalid cases remain **Guard-only**, not Neural input. No Qwen/T36 inference, OS changes or retraining in this benchmark.
- Recomputed TP, FP, TN, FN, accuracy, Brier directly from paired saved probabilities and original labels. Reconstructed all 38,000 R1/R2 head probabilities from actual stored logits and the R1 common temperatures with **max absolute discrepancy exactly 0.0**. Hashes of RUN_LOCK and R2 predictions match report.
- R1 and R2 primary comparison uses identical case inputs, original labels, temperatures (sem 6.2631090085372705 / task 1.5273146488340268), thresholds (sem 0.9 / task 0.5). Improvements under primary protocol therefore cannot be due to a changed decision threshold or labels.

## Primary strict same-label comparison — all 9,500 neural cases

| Metric | Q_sem R1 | Q_sem R2 | Q_task R1 | Q_task R2 |
|---|---:|---:|---:|---:|
| Accuracy | 82.39% | **98.03%** | 37.37% | **73.25%** |
| Precision | 75.34% | **99.94%** | 34.76% | **75.17%** |
| Recall | **98.32%** | 96.28% | **64.55%** | 49.47% |
| F1 | 85.31% | **98.07%** | 45.19% | **59.67%** |
| Specificity | 65.13% | **99.93%** | 19.25% | **89.11%** |
| False accepts / FP | 1,590 | **3** | 4,603 | **621** |
| False accept risk among accepts | 24.66% | **0.063%** | 65.24% | **24.83%** |
| Brier | 0.23261 | **0.01928** | 0.51737 | **0.25334** |
| ECE10 | 0.26248 | **0.07425** | 0.54454 | **0.27455** |
| Positive classification coverage | 67.86% | 50.09% | 74.27% | 26.33% |

Confusion:
- Q_sem R1 TP 4857 / FP 1590 / TN 2970 / FN 83; R2 TP 4756 / FP 3 / TN 4557 / FN 184.
- Q_task original R1 TP 2453 / FP 4603 / TN 1097 / FN 1347; R2 TP 1880 / FP 621 / TN 5079 / FN 1920.
- Pairwise sem change: 1,598 wrong→right, 112 right→wrong; task original 4,020 wrong→right, 611 right→wrong.
- Trade-off: R2 is **more conservative**; false accepts fall greatly but more positive cases are rejected; raw classification coverage falls. Do NOT present only Accuracy.

### Original, previously inspected final_test partition
750 Neural + 150 Guard-only cases:
- Q_sem R1 accuracy 85.73% → R2 100%, FP 107 → 0.
- Q_task *original task labels* accuracy 36.13% → 71.60%, FP 380 → 92; Recall 67% → 59.67%.
- This is a synthetic diagnostic on a previously inspected family split, not a fresh blind real-user test.

## SECONDARY — corrected Q_task contract, BOTH models rescored with same corrected labels

Old \`asr_negation_error\` y_task referenced a hidden original human goal unavailable to the inference input; for observed "do not" + proposed action, repaired observable-task label is NEGATIVE. Old \`task_failure_unobservable\` y_task falsely asserted failure despite no existence evidence; corrected label is UNKNOWN and excluded. These are *better-defined targets* and crucially **both R1 and R2 use the same corrected labels** (n=7,980).

| Metric | R1 | R2 |
|---|---:|---:|
| Corrected Q_task Accuracy | 53.72% | **97.36%** |
| Precision | 33.84% | **91.99%** |
| Recall | 98.84% | 97.37% |
| F1 | 50.42% | **94.60%** |
| Specificity | 39.62% | **97.35%** |
| FP | 3,671 | **161** |
| FN | 22 | 50 |
| False-accept risk | 66.16% | **8.01%** |
| Brier | 0.37918 | **0.02116** |
| ECE10 | 0.42207 | **0.01857** |

Corrected original final_test: 630 task-labeled Neural, R1 accuracy **50.63%**, R2 **91.43%**, R1 FP 311 → R2 54. Even on these synthetic known-label cases, R2 false accept among accepted is **26.47%** on final_test, NOT zero.

## Residual failure mechanisms

R2 task FPs under the ORIGINAL labels partition:
- observable virtual file missing 126 / 1,520 (corrected labels likewise 126 FPs),
- unobservable resource missing 490 / 1,520 (must be **UNKNOWN** in corrected task evaluation),
- wrong intent same roles 5 / 760.
- Negated decoys R2 FP **0** for Q_sem and Q_task on 1,900 old cases (R1 1,358 sem and 1,570 task).
- R2 negative task decisions on 1,870 / 1,900 simulated ASR negation examples are counted FALSE NEGATIVES by *incorrect original hidden-goal* label; the corrected label counts only **30 false accepts**, highlighting why the primary original score is not a properly defined operational task statistic.
- Corrected task false accepts n=161 include 126 resource-visible +30 observed negation +5 wrong intent; threshold or data/pipeline changes still matter.
- Original fresh 4,080-case R2 holdout separately showed COPY_FILE phrase variant-0 false rejects. On this old reused 11,400 benchmark Q_sem has 98.03% overall and COPY_FILE 95.0%; this does **NOT** eliminate fresh-language generalization failure.

## Decision

**Same-case diagnostic COMPLETE; substantial R2 synthetic improvement independently verified by raw JSONL arithmetic.** It is **not** 100% resolved or Windows task-success validated. The R2 training uses source families from original \`verifier_fit\`; 4,000 of these old neural items overlap R2 training-source families, and the original \`final_test\` partition was already examined, so all-split aggregate is not independently held out. The newer 4,080 fresh synthetic family-disjoint R2 holdout remains essential contextual evidence.

Proceed with Stage 02 controlled Windows benchmark design while ensuring trusted read-only OS existence evidence reaches Q_task if used. Do not auto-install/promote R2 as sufficient Windows execution authority. Preserve all R1 and R2 ZIPs, avoid deleting safeguards, and do not claim Task success from synthetic proxy labels.

**No raw private cases, model weights or transcript records committed in this document.**
