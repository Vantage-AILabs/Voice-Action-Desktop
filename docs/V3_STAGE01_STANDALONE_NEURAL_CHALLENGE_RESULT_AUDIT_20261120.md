# Stage 01 Standalone Neural Challenge — Evidence Audit and Decision

2026-11-20. Uploaded ZIP: \`V3_STAGE01_STANDALONE_NEURAL_CHALLENGE_20261120_R1_RESULTS_READY_FOR_WINDOWS.zip\`. This audit is based on exact uploaded JSONL, hashes and summary (NO rerun of inference). Raw cases must remain in ignored local artifacts/Drive, not committed here.

## Integrity and completion — PASS

- ZIP CRC PASS; 9 files, including \`RUN_LOCK.json\`, \`CHALLENGE_MANIFEST.json\`, \`CHALLENGE_CASES.jsonl\`, \`NEURAL_RESULTS.jsonl\`, \`FINAL_REPORT.json\`, \`REPAIR_PLAN.json\`, \`SUMMARY.md\`, two risk–coverage plots.
- Exactly **11,400 unique challenge rows**, **9,500 unique Neural scoring rows** whose IDs exactly match the eligible challenge cases, and **1,900 guard-only malformed rows**. All six frozen source splits represented.
- \`CHALLENGE_CASES.jsonl\` SHA256 \`3eedd0ff8796b8ed2dac3d79369e423200ec8722990e833b07f9d59046e9ad0b\` matches manifest, report and lock.
- \`NEURAL_RESULTS.jsonl\` SHA256 \`e2c391f6c4d524524343c015b3b74f214defe10552a7341bb5120dd4e31cf338\` matches final report.
- \`RUN_LOCK.json\` SHA256 \`c2eee8b653cec088f6aa46532cda67a1525e7ef68d51fcb3af075a97b98fac0a\` matches report.
- Checkpoint SHA256 \`f8a641248eeb68946bccbb041a1840801edc0785def40e360120a4623b7d4a33\` agrees with originally trained full checkpoint. No Qwen/T36, Windows executor or new training used.

## Frozen threshold test results (synthetic, final_test neural-scored n=750)

| Metric | Q_sem (threshold 0.9) | Q_task (threshold 0.5) |
|---|---:|---:|
| Positives | 390 | 300 |
| Negatives | 360 | 450 |
| TP | 390 | 201 |
| TN | 253 | 70 |
| FP | 107 | 380 |
| FN | 0 | 99 |
| Accuracy | 85.73% | **36.13%** |
| Precision | 78.47% | 34.60% |
| Recall | 100% | 67.00% |
| Specificity | 70.28% | **15.56%** |
| False-accept risk (of accepted) | 21.53% | **65.40%** |
| Brier | 0.23927 | 0.52655 |
| ECE10 | 0.27881 | 0.55151 |

This is NOT a new independent natural-language benchmark: test families belong to the old synthetic source grammar, and this final_test family partition was previously inspected. All labels are programmatic, some use simulated ASR and virtual OS resource state.

### Failure modes, frozen final_test
- \`negated_decoy\`, 150 cases, both labels false. **Q_sem FP=94/150**, **Q_task FP=134/150**. Example: "Send a copy of A, not B" while proposal copies B; exact alias and span checks may pass and neural should reject the meaning.
- \`wrong_intent_same_roles\`, 60 negatives. Sem FP=0, Task FP=6; this category is much better.
- \`task_failure_observable\`, 120 Q_task negatives. **All 120 falsely accepted** despite explicit simulated \`source_exists=0\`/other availability feature. Neural Q_task decreases somewhat but remains above threshold.
- \`task_failure_unobservable\`, 120 Q_task negatives. **All 120 falsely accepted**, but this is partly an **observability impossibility**: model does not have real OS file-existence evidence in this scenario. Cannot fairly demand detection of an unobserved change; must use Unknown/hard checks instead of treating every such label as a learnable neural error.
- \`asr_negation_error\`, 150 cases with \`y_sem=0, y_task=1\`. Sem FP=13; Task **FN=99**, but Task gold denotes a *hidden original human action* whereas observed text says "do not". With no original-goal evidence in the input, y_task is not fully identifiable; must not blindly train against this contradiction.
- \`aligned_correct\`, 150 positives: both heads TP=150/150.

These results show BOTH (a) real separable neural weaknesses on observable invalid proposals (negated decoys, simulated visible non-existent files) and (b) counterfactual labels that require additional evidence the current runtime does not provide. Do not conflate them.

## Calibration and stage gate

Notebook's synthetic policy threshold search found **no acceptable threshold** satisfying its false-accept risk target. \`sem_recalibrated_policy\` and \`task_recalibrated_policy\` effectively select threshold=1.0, accept=0: this is *abstention*, not a solved calibration. Q_task synthetic temperature search saturates the range near 30; a simple temperature change cannot repair semantic discrimination or provide missing OS evidence.

\`REPAIR_PLAN.json\`: **NEEDS_REPAIR**, 7 reasons incl. low specificity and high false accepts. Stage 01 **execution/coverage complete but neural challenge PASS GATE NOT MET**. Do not automatically promote \`task_head_validated\` deployment claim or lower executor safety checks. Existing trained Q_task stays available as a research score/diagnostic signal; it must not automatically permit file operations.

## Next work — single targeted Stage-01 repair loop (NOT rerunning 6,080 Qwen/T36)
1. Fix the **label/input contract** for Q_task. If target means \`task success given current observed proposal + trusted workspace snapshot\`, ensure actual trusted OS evidence is available. For hidden original user intent / simulated ASR misrecognition, mark gold unknown unless independent original-goal evidence is explicitly supplied; do not expect a predictor to infer unobserved intent. Keep Q_sem focused on transcript–proposal semantic agreement.
2. Collect/expand clean, validated, guard-passing hard negatives, especially negated decoys with correct aliases/spans and observable file-not-found state; preserve group and template separation from any future final_test.
3. Perform targeted dual-head retraining or Q_task-specific corrective training using train-only families, comparing frozen baseline and corrected checkpoint with a **freshly frozen, template- and family-disjoint** challenge. Guard-only malformed cases remain separately reported.
4. Recalibrate on separate calibration split, select thresholds on policy split, keep fresh final test untouched. Report per scenario and four label quadrants plus Neural-only vs Guard-only vs full product. Preserve original checkpoint, original 6080 full-pipeline ZIP and this failing Challenge ZIP as immutable evidence.

Controlled Windows Stage 02 can be built in parallel for real postconditions, but it is not a substitute for closing Stage 01 Neural Challenge. This audit does not claim the weights were repaired or revalidated.
