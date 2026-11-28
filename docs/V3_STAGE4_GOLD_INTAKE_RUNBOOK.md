# V3 Stage 4 — Genuine independent Verifier gold intake and adjudication
Date: 2026-11-19 | Branch: `v3` | Research R3
**Status:** TOOLING IMPLEMENTED + FIXTURE-TESTED; **NO HUMAN GOLD DATA COLLECTED, NO TASK-HEAD TRAINING, NO DEPLOYMENT CALIBRATION**.

## Purpose
Construct a supervised, independently reviewed corpus for two different questions:

- **`y_sem`:** Is the *frozen upstream proposal* consistent with the **recognized observed text**? The reviewer considers the observed ASR/NLU text, proposed intent, slot values and candidate/entity consistency. The reviewer must **not** see the original human goal when making this judgment.
- **`y_task`:** Does the *same frozen proposal* achieve the independently written **original user goal** for the specified approved test workspace, including exact entity IDs, required arguments and expected postcondition? A wrong ASR transcription can produce `y_sem=1` and `y_task=0`. This label requires the original goal to have existed **before** the model prediction. A model-generated response cannot serve as its own ground truth.

Both labels are `0`, `1` or **unknown/null**, with independent label masks. A `NO_ACTION` or `OOS` label never authorizes executing an action. There is **no direct executable/OS write path** in this Stage-4 tooling.

## Prerequisites before an eligible real row exists
1. Use a **disposable approved Desktop workspace**; no private filenames, account folders or unconsented recordings. Pseudonymize case/family/speaker/consent IDs. For volunteers, obtain consent/retention and check university ethics rules.
2. Create **human-authored** `original_goals.jsonl` records containing one independent reference request, intended Desktop intent and **canonical arguments/entity IDs** recorded in the agreed workspace snapshot, expected postcondition, source version/permissions and preassigned partition. A user's own typed Desktop request is sufficient for the first **text-only** review profile; a volunteer recording is not mandatory.
3. Freeze the goals, reference text and **global split assignment before anyone views model outputs**. The tool stores exact bytes with SHA-256 and rejects overwriting, cross-split shared family IDs and exact normalized reference text, plus reused speaker/session/template/workspace groups. `captured_before_prediction=true` is only a provenance declaration: independent chronology verification is still external.
4. Run the **already frozen** genuine Whisper/Qwen LoRA or T36 release, and retain the actual untouched DesktopService `observation` / ASR / NLU attempts / action proposal, source device and model hashes. Never fabricate a `real_model` flag, hand-edit proposals, infer model hashes, reconstruct wrong ASR, or replace them with synthetic Lab fixture rows. Use a separate request per backend if necessary but join by the frozen `case_id`.
5. Prepare separate **blinded semantic** queue and **original-goal-visible task** queue. Neither is automatically a `y_sem`/`y_task` label, and both set `calibration_eligible=false`.
6. Review each head independently. First and second reviewers get distinct pseudonymous IDs, provide `label` (0 or 1) and an evidence reason. If both agree, mark the row `agreed_dual_review`; if they disagree, a **third distinct adjudicator** must resolve. Disputed/single-review items stay unlabeled. The reviewed label still cannot be promoted automatically into deployment calibration.
7. Partition by source profile and frozen producer. Before actual Stage 5 training, independently verify the full source/license/model hashes, real producer error distribution, positive and negative support per partition, adjudication, grouped holdout and calibration policy gate.

## JSONL intake fields
One JSON dictionary **per line**, all source records local/private under `artifacts/local/v3/gold/<run-id>/`.

Required:
- `case_id` (globally unique), `family_id`, `split` (one of `verifier_reserve`, `model_selection`, `temperature_calibration`, `policy_selection`, `held_out_test`).
- `profile="desktop"`, `provenance="human_desktop_text"` OR `"consented_desktop_speech"`, `source_version`, `source_license_or_consent`, `captured_before_prediction=true`.
- `reference_text` **written from human intent**; `workspace_version` and `workspace_snapshot_id` for the known approved disposable workspace.
- `original_goal: {"intent": ..., "arguments": {...}, "expected_postcondition": ...}` with exact entity IDs. Standard allowed intents are eight Desktop labels from the original capstone specification. Task annotations need exact target and safety context even if initial request was ambiguous; **unknown original target must remain unknown** rather than guessed.
- Optional leakage group keys: `workspace_family_id`, `speaker_group_id`, `session_group_id`, `generator_template_group`, `source_recording_id`. These keys **must not cross splits**.
- For consented speech, mandatory `consent_record_id` and `speaker_group_id`. Never commit `audio_ref` or confidential file paths to GitHub.

*Illustrative dummy schema only; **not** a real human-labeled record and **not** to be used for research scoring:*

```json
{"case_id":"EXAMPLE_ONLY_001","family_id":"dummy-family","split":"verifier_reserve","profile":"desktop","provenance":"human_desktop_text","captured_before_prediction":true,"source_license_or_consent":"team-authored test only","source_version":"dummy-v1","reference_text":"Open the approved Calculator","workspace_version":"disposable-workspace-v1","workspace_snapshot_id":"dummy-snapshot","audio_ref":null,"original_goal":{"intent":"OPEN_APP","arguments":{"app_id":"app-calculator-dummy"},"expected_postcondition":"Calculator opens in the disposable test environment"}}
```

The sample is **not** an approved record and should never be counted towards human-gold evidence.

## CLI commands
No GUI integration, no network calls, no model loads. Python 3.11 standard library suffices. Place input/output under `artifacts/local/`, which is gitignored.

```powershell
# 1. Freeze the original human-authored goal/split BEFORE producer inference
py -3.11 -m scripts.v3_verifier_gold freeze --goals artifacts/local/v3/gold/new-001/original_goals.jsonl --out-dir artifacts/local/v3/gold/new-001/frozen

# 2. AFTER freezing, run the unchanged model(s) yourself;
#    wrap each actual full response with case_id, producer_kind and verified model_checksums
py -3.11 -m scripts.v3_verifier_gold prepare --frozen-dir artifacts/local/v3/gold/new-001/frozen --responses artifacts/local/v3/gold/new-001/real_responses.jsonl --out-dir artifacts/local/v3/gold/new-001/review_queues

# 3. Collect distinct reviewer votes per pair/head and audit labels
py -3.11 -m scripts.v3_verifier_gold review-audit --queues-dir artifacts/local/v3/gold/new-001/review_queues --reviews artifacts/local/v3/gold/new-001/review_votes.jsonl --out artifacts/local/v3/gold/new-001/review_audit.json
```

### Exact real-response wrapper contract
The `real_responses.jsonl` file is **not** the direct unchanged DesktopService output: it is a line-per-case **envelope** that includes the unchanged response as `response`, the independently pinned `case_id`, actual observed producer kind and verified 64-character model/Resolver SHA-256. The `response.observation` must hold genuine `nlu_result.backend_attempts` with the same `backend` marked `ok`, `request_id` consistent between NLU and proposal, an original `action_proposal` and the original `asr_result.recognized_text` if speech. The `model_checksums.nlu_model_sha256` is a checksum of actual loaded weights/model release (including adapter provenance where applicable); the schema currently demands one 64-character NLU hash plus one 64-character Resolver hash, but Stage-5 must still pin all base/adapter files individually.

```json
{"case_id":"EXAMPLE_ONLY_001","producer_kind":"local_real_model_inference","model_checksums":{"nlu_model_sha256":"<actual-64-character-hex-SHA256>","resolver_sha256":"<actual-64-character-hex-SHA256>"},"response":{"observation":{"asr_result":{"status":"ok","recognized_text":"open calculator"},"nlu_result":{"request_id":"example-id","backend":"qwen_4b_qlora","backend_attempts":[{"backend":"qwen_4b_qlora","status":"ok"}],"fallback_used":false},"action_proposal":{"request_id":"example-id","workspace_version":"disposable-workspace-v1","intent":"OPEN_APP","arguments":{"app_id":"app-calculator-dummy"},"resolution_status":"complete"}}}}
```

The angle-bracket checksum placeholders in this **documentation example** are not valid tool inputs. Do not generate a report by claiming those example values came from real inference.

### Reviewer votes
Line-per-decision fields: `pair_id` (format `case_id::backend`), `head` (`sem` or `task`), `label` (integer 0 or 1), `reviewer_id` (pseudonym), `reason` (actual independent judgment). Unknown/unreviewed rows should **not** appear in the vote file. For conflicting first two votes, a third distinct review is required with `adjudication=true`. The reviewed output contains **only labels and anonymous case references**, not original text/workspace contents; still keep it local/private. The output never grants task-head calibration.

## Code & built-in safeguards
- `scripts/v3_verifier_gold.py`: immutable (write-once) frozen goals, SHA verification, disjoint original family/text/speaker/session/workspace groups, verified real-producer status and matching request IDs, voice profile requires Whisper, Qwen/T36 kept separate, blinded semantic queue, task-review queue with original goal, two-reviewer agreement or third-party adjudication and write-once audit.
- `tests/calibration_lab/test_v3_verifier_gold.py`: only synthetic/dummy unit fixtures, **not** collected real model observations. CI runs on Windows and Linux. No new trained model or actual reviewer label is produced by these fixtures.
- The tool performs schema and provenance **consistency checks**, not cryptographic attestation of a human's intent or a local model execution. Manual provenance/independence verification remains necessary before any dataset release.

## Stage 4 exit gate — NOT MET UNTIL ACTUAL DATA EXISTS
Expected evidence: genuine observed proposals generated from locked upstream models, independent original goals written before prediction, separate transcript semantic judgments and original-task judgments, disagreement adjudication, group-disjoint partitions and per-backend/profile 0/1 support counts. Required future Stage 5 `Q_task` support thresholds in `docs/V3_VERIFIER_EVIDENCE_PROTOCOL.md` must be satisfied before claiming deployment calibration.

As of this document's creation **0 verified genuine human-labeled rows, 0 released task-head calibration datasets**, no model training, no Windows mutations. All existing Smoke/Balanced/Stress baselines remain frozen.


## Stage-4 operator-local usability extension — 2026-11-19
The source-only one-command workflow is now documented in **[V3_STAGE4_LOCAL_COLLECTOR_GUIDE.md](V3_STAGE4_LOCAL_COLLECTOR_GUIDE.md)**.

- \`scripts/v3_stage4_collect.py capture\` interactively captures human-authored text goals and current approved app/file/folder target IDs and freezes them with SHA **before any inference**. No need to hand-edit original-goal JSONL.
- \`scripts/v3_stage4_collect.py infer\` loads actual **existing** Qwen LoRA + base and/or DistilBERT T36-B releases, hashes all selected release weight files, runs **only DesktopDryRun**, logs all valid and missing proposals and automatically creates two separate blinded review queues. This is a **text-only local model path**, not an actual ASR recording and not an executable desktop action.
- \`scripts/v3_stage4_review.py review\` interactively asks human reviewers to select \`0\`/\`1\`/Skip with explicit rationale; \`merge\` combines independent vote files. Disagreements need an actual third reviewer and review-audit, not an automatic majority label.
- All source/queue/vote files remain in \`artifacts/local/v3/gold/\` and are never committed by the tool. No human user goals, local weights, volunteer recordings or raw audio were supplied in this build; runtime/weight inference **not demonstrated in GitHub CI**.
- The original three frozen 18/256/800 local synthetic inference Baselines remain unchanged and must not be passed off as independently human-labeled task data.

**What is finished now:** the complete on-device collection workflow's source code, documentation and mocked regression tests. **What is still needed to close Stage 4:** real independent goals captured by the operator *before* predictions, their genuine local model responses, at least two independently reviewed votes per head and adjudication, independent source/split verification, and enough human-gold correct/incorrect support for any later deployment-calibrated task head.
