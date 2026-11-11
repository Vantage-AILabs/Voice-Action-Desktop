# Desktop pipeline merge handoff

Audit date: 2026-11-11. Status: ready for a joint CPU dry-run after checkpoint access is verified. Live execution and end-to-end acceptance remain pending.

| Component | Source ref at audit | Artifact |
| --- | --- | --- |
| ASR | `asr/control750-local-ready` at `b7eb071c5f515214d6370e46dac7b552bc60d787` | [Control750 CT2 FP16 release](https://drive.google.com/drive/folders/1TeOcBrQbrbD83XDCd1h4wfPAmfETSwaJ) |
| NLU and Resolver | `nlu-integration` at `d6633af98f41c84d447c4a228a76777934fd7590` | [T36 release](https://drive.google.com/file/d/16BhXHnq3qziBrLwB1e3OMsKT_A5kn3g3/view) |
| Verifier | `feature/verifier-policy-barbod` at `057ff85ab4041b3a293e306303cbb33998e77531` | `experiments/verifier/02-runs/verifier-role-blend-a050-d8470acf/` in Barbod's Drive |

## Artifact identity

- ASR ZIP: `Control750-CT2-FP16-9b107311dd8a.zip`, 1,623,234,605 bytes, expected SHA-256 `919c8ee07873dd08aac843d3640af76a7de739020563010b568468f202837a44`. Project and backup copies have the same filename and size. Verify bytes before loading.
- NLU: use the T36 release for reproducing the audited path. The Resolver run used saved T36 predictions with SHA-256 `9b3ba4356dbc60145040d266637aa8129b2b28212399a94ae788d2a49cc9be4c`. If selecting another backend, run its acceptance checks separately.
- Verifier: keep `model.safetensors`, `encoder_config/` and `tokenizer/` together. Expected weights SHA-256 `531e3fdb4d8628c4c133abec3985b3ee61a7bef147c68350f552a544df73376e`. The checkpoint is in the private backup. Verify Amir can access the agreed checkpoint before scheduling the run.
- `verifier-q-task-copy-move-pilot-eecc4333` is a research artifact. It did not improve the 150/150 destination pair ranking of the semantic baseline. Real-error validation remains open.

## Evidence and integration checks

1. The Resolver replay `desktop-reserve-resolver-d6633af-177196ad` used commit-verified code and 160 fixed T36 predictions. Eight rename failures became correct, 81 stayed correct, and 71 stayed unknown. Its proposals and labels matched the offline reference replay on all 160 requests.
2. Both code branches carry identical `src/shared/rename_target.py`. Keep one copy when merging. Preserve the exact lookup evidence and pass it with the same proposal, request ID, and workspace version.
3. Run the ASR, NLU, Resolver and Verifier suites on the joint branch. Add an integration regression for spoken PDF rename with an exact source, a changed target, and ambiguous source evidence. The local joint regression passed, but is not yet tracked on a joint branch.
4. Start with a dry run using a disposable workspace. Check copy, move, rename, ambiguity, and no-action. Verify the proposal fingerprint and capture the ASR/NLU/Resolver identifiers with the score.
5. SemanticRuntime emits an uncalibrated `semantic_logit`. Keep the dry run observational. Before action execution, validate the chosen policy and thresholds on independent data with the actual frozen producers.
6. Keep input archives and run directories in place. Existing Colab jobs refer to their exact paths. The pre-fix resolver bundle, older checkpoints, calibration pilots, and labeled runs are retained for reproducibility.

Drive evidence in Barbod's backup: `experiments/verifier/02-runs/desktop-reserve-resolver-d6633af-177196ad/report.json` and `task_labels.jsonl`. The training and reserve inputs are under `experiments/verifier/01-inputs`.
