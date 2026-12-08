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
3. Deliver the first ticket together: ordered 12+12 schema, small dual-label fixtures, forward and masked-loss smoke, and a policy stub with confirmation/cancel fixtures. Exercise the 128/128/384 shapes, missing features, and batches without task labels on CPU with a tiny locally configured encoder. This checks mechanics; a pinned pretrained DistilBERT run is a separate check. Keep original goal and expected IDs in the offline scorer view. Synthetic proposal mutations supervise only semantic agreement.
4. Verify realized split/family IDs and pin both upstream producers plus resolver/index configuration before generating actual reserve predictions. The Desktop repo plan and master handoff specify different seeds. Use and audit the realized manifests before deciding whether a data migration is necessary.
5. Fit the independent two-head DistilBERT verifier and controls. Compare text-only, concatenation and interaction fusion, plus numerical logistic regression and rules. Mask unknown labels per head. Start with a small dry run after the manifest checks pass.
6. Use separate model selection, temperature and policy splits. Gate task-score deployment per profile on at least 100 correct and 100 incorrect original requests and 30 families per outcome in reserve and in combined temperature+policy, with both outcomes in each calibration subset. Fall back to validated semantic scoring or hard rules as defined in the handoff. Tune utility on policy data, report wrong accepts, coverage/risk, Brier and latency, and reserve final evaluation for the frozen pipeline.

## Storage

Version source, configs and small evaluation summaries in Git. In project Drive under `02-experiments/verifier`, use `01-inputs` for frozen manifests and producer evidence, `02-runs` for checkpoints and run logs, and `03-calibration-eval` for calibration, policy and evaluation outputs. Reference existing datasets by version/hash.

## Preflight gates

- Shared contracts have the same Git blob `b9eae088d7ff09b02c2909bd0dbecc450392d5dc` on the verifier, ASR and NLU branches. Build against those contracts in this branch. Use fixed producer fixtures for the first ticket.
- The Desktop stage-16 bundle lists fit, verifier_reserve, model_select and final_test. It does not list separate temperature or policy manifests. Locate the existing role assignments or define audited family-disjoint development subsets before calibration. Final test stays held out.
- The handoff uses split seed 17, while the repo Desktop plan declares 2026. Before any training, audit the realized IDs, families, normalized text duplicates, label and profile coverage, and intersections with upstream ASR/NLU training. Record actual manifest hashes and seeds. Do not regenerate data solely to align a config seed.
- Start semantic data preparation from allowed fitting families. Generate positive and deliberately changed intent/slot pairs after assigning families to partitions. Use type-correct, non-equivalent negatives and sample-review them. Mark synthetic task targets unknown; check observed transcripts before assigning semantic labels to real upstream outputs.
- Keep model code in `src/verifier/`, routing in `src/policy/`, settings in `configs/verifier/`, pilot tests in `tests/verifier/` and Colab launch notebooks in `research/notebooks/verifier/`. Store fixtures with the tests. Keep large artifacts and training manifests in the designated Drive folders.
- The verifier branch's `requirements/local.txt` is not a usable verifier dependency spec and `requirements/train.txt` is empty. Specify and pin the verifier pilot environment separately. Run local contract and CPU smoke checks before provisioning GPU training. No user uploads or Colab setup are needed for the first ticket.

## Delivery in parallel

- Reuse the existing Desktop fit/reserve/model-select manifests and SLURP fit/reserve artifacts. Prefer the existing Desktop audio bundle and its ID joins. Audit split membership, goal/registry IDs and available audio first. Use small hand-authored examples only as test fixtures; do not collect or generate a replacement training corpus.
- Keep the first merge candidate runnable with the rules fallback, a nullable task score and an explicit unvalidated task-head state. Test confirmation and cancel in a disposable workspace. This permits integration while learned scoring is still being validated.
- Produce task evidence in parallel. Pin Control750, one runnable NLU checkpoint and its tokenizer/label map, and the resolver, registry and workspace versions. Start with a small reserve-only batch. Join audio, observed transcript, real proposal and independently stored original goal by stable IDs; validate join coverage, producer provenance and outcome counts before scaling. Compare the intent and required resolved IDs/state with the goal. Preserve unknowns and hard-check routing separately.
- If the team has a runnable interim parser before its final model, use it for an explicitly versioned integration run. A changed parser or resolver requires regenerated reserve/development evidence and verifier fitting/calibration as applicable. Synthetic proposal mutations never substitute for task outcomes.
- The inspected NLU branch has training and proposal-builder code, but no confirmed runnable frozen checkpoint in the repository. To unblock real task scoring, obtain the team's checkpoint or inference command, tokenizer/label map and pinned resolver/workspace setup. Reuse saved reserve predictions only when their producer and split provenance match.
- Enable the task score only after support, calibration and policy checks pass. If the deadline comes first, merge the integration with the explicit fallback and keep learned task scoring disabled.

## Selected semantic development candidate

`verifier-mixed-semantic-9c2c234f` in the personal verifier run backup is the selected development candidate. User-reported fixed-development results: Desktop intent ranking 930/1000, slot ranking 749/750, BCE 0.308947; SLURP intent ranking 825/908, BCE 0.395384. Desktop parent: 923/1000, 749/750, 0.352796; its SLURP ranking was 799/908. The SLURP-only parent scored 809/908. The mixed run used 64 updates with one 16-example batch per profile per update (1024 consumed per profile).

Freeze this candidate for the next stage. Synthetic negative rankings are development evidence. Audit calibration and policy manifests against actual training and selection families before fitting any temperature or threshold. Keep semantic calibration pending and task scoring disabled pending real frozen upstream reserve predictions and support validation.

## Desktop slot-negative temperature pilot

All four audited Desktop splits (fit, model_select, temperature, policy) had zero pairwise overlap in family IDs, normalized texts and normalized literal templates. With NEW and DEST aliases, the corrected pilot scored 264 complete executable requests per split with one synthetic wrong-slot negative each; 236 rows per split were outside this slice. The frozen mixed candidate gave T=3.28708148. On policy, BCE fell from 0.69101024 to 0.52533627 and Brier from 0.21188122 to 0.17256790. Report: desktop-temperature-pilot-a66adc1a.json. This temperature applies only to the balanced reference-text synthetic slot experiment. Deployment calibration and task scoring remain pending actual frozen producer proposals.

## Role-swap development candidate

Selected `verifier-role-blend-a050-d8470acf` in the personal verifier run backup, a 50% interpolation between `verifier-mixed-semantic-9c2c234f` and `verifier-role-swap-candidate-3e93d9a9`. User-reported checkpoint SHA-256: `531e3fdb4d8628c4c133abec3985b3ee61a7bef147c68350f552a544df73376e`.

On the same development sets, swapped roles improved from 118/250 to 245/250, copy versus move stayed 250/250, Desktop wrong-slot stayed 749/750, Desktop wrong-intent changed from 930/1000 to 919/1000, and SLURP changed from 825/908 to 822/908. Desktop BCE worsened on the three non-role-swap slices. Keep the mixed parent as a comparison. The earlier temperature does not apply to this checkpoint. Deployment calibration, task-head validation and evaluation on actual frozen pipeline proposals remain pending.

## Integration entry point

`SemanticRuntime(checkpoint, expected_sha256)` loads the local two-head artifact on CPU by default. Pass ASRResult, ParseResult, ActionProposal and the resolution_evidence returned by the same trusted proposal-builder call, plus the pinned resolver configuration ID. It checks proposal identity, observed spans and exact resolved IDs and emits an uncalibrated semantic logit only. Non-executable, unresolved or unsupported evidence stays unscored. Route decisions through the rules policy until learned scoring is validated. Run `python -m unittest discover -s tests/verifier -v` for the CPU smoke suite. A tiny local checkpoint exercises loader and resolver binding; run the actual blend checkpoint with the final producer batch next.

`python -m src.verifier.task_labels GOALS.jsonl PROPOSALS.jsonl LABELS.jsonl` joins actual resolved proposals with independent offline goals. The `task_support` function checks request/family separation and outcome counts. Feed real eligible rows per frozen producer/profile; for temperature and policy, use the score-stage population. Search outcomes and ambiguous goals remain unknown without additional evidence. The Desktop draft temperature and policy manifests each have eight families; if these remain the family units for the combined slice, the required 30 families per outcome cannot be reached from these files alone. Keep task deployment disabled until a family-audited evaluation set satisfies the gate.

## Pause and resume

The four Desktop working copies (fit, model-select, temperature and policy, named verifier-desktop-*-v001.jsonl) are now alongside the generated Desktop/SLURP pairs under the personal backup's experiments/verifier/01-inputs. Update earlier Colab input paths that pointed to the My Drive root. The selected blend remains under 02-runs, with weights, tokenizer, encoder config and report. Both pilot temperature reports are retained under 03-calibration-eval. Resume with a small real reserve batch when a pinned NLU checkpoint and inference entry point are available.
