# Verifier and Policy start point

Audit date: 2026-11-07. Design authority: Voice_Assistant_Master_Handoff_EN.md v2.0.0, sections 8 and 13–18.

## Checked starting state

- This working branch starts from the existing verifier branch at `2a5886a939dfdeea7fd9fba7bcec08c4d5a263e0`. Its verifier and policy source folders contain placeholders.
- The shared contracts already define ActionProposal, VerifierResult and DecisionResult. Reuse the existing action proposal schema. The feature schema file on the NLU branch is empty.
- The NLU branch at `ba762af512acaf4c6318bc614a0629492153d00a` has an ActionProposalBuilder and resolver code. The audit did not establish a frozen NLU checkpoint/export or a complete reserve-prediction manifest.
- Control750 CT2 FP16 is the ASR integration candidate. Bind predictions to its actual producer configuration and keep the unavailable critical-word confidence marked missing.
- Drive already contains `02-experiments/verifier`, a SLURP fit/reserve manifest with reserve labels, and a Desktop/NLU dataset integration bundle. Artifact presence does not establish cross-producer split compatibility.

## First implementation slice

1. Pin the existing contracts and map the resolver evidence fields to the ordered feature specification in section 13. Use 12 nullable values and 12 missing flags. Preserve observed zero/false, mark missing margins and unavailable confidences, and fit any scaling on reserve only.
2. Build an executor-free rules baseline with proposal identity binding and explicit accept/clarify/reject/no_action routing. Test unsupported/negated commands, missing and ambiguous fields, malformed proposals, permission and stale-state outcomes. Workspace checks are supplied by an approved registry/state boundary. A mutation accepted by policy still needs preview, explicit confirmation bound to the same proposal, and fresh executor checks.
3. Build a small semantic fixture set from permitted fitting families. Label agreement with observed text separately from original-goal correctness. Artificial intent/slot mutations supervise semantic agreement only. Keep original goal and expected IDs in the offline scorer view.
4. Verify realized split/family IDs and pin both upstream producers plus resolver/index configuration before generating actual reserve predictions. The Desktop repo plan and master handoff specify different seeds. Use and audit the realized manifests before deciding whether a data migration is necessary.
5. Fit the independent two-head DistilBERT verifier and controls. Compare text-only, concatenation and interaction fusion, plus numerical logistic regression and rules. Mask unknown labels per head. Start with a small dry run after the manifest checks pass.
6. Use separate model selection, temperature and policy splits. Gate task-score deployment per profile on at least 100 correct and 100 incorrect original requests and 30 families per outcome in reserve and in combined temperature+policy, with both outcomes in each calibration subset. Fall back to validated semantic scoring or hard rules as defined in the handoff. Tune utility on policy data, report wrong accepts, coverage/risk, Brier and latency, and reserve final evaluation for the frozen pipeline.

## Storage

Version source, configs and small evaluation summaries in Git. In project Drive under `02-experiments/verifier`, use `01-inputs` for frozen manifests and producer evidence, `02-runs` for checkpoints and run logs, and `03-calibration-eval` for calibration, policy and evaluation outputs. Reference existing datasets by version/hash.
