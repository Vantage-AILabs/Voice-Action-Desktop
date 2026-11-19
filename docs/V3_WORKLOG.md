# V3 Persistent Worklog & Evidence Register
This file is the durable continuity index for V3. Future session work should start by reading:
1) `docs/V3_MASTER_PLAN.md`
2) `docs/V3_VERIFIER_EVIDENCE_PROTOCOL.md`
3) this worklog, plus linked run artifacts.
Add entries chronologically; never silently rewrite experimental results. When changing interpretation, append a dated correction.

## Entry V3-0001 — 2026-11-19 — Branch and research/product scope lock
**Type:** project setup, evidence planning only
**Branch:** `v3`
**Branch base SHA:** `980ac693806c1e9cb364c901c068e0167816bcd1`
**Reason for base:** descends from V2 product branch and includes original pre–Train T36 Calibration Lab, corrected 256/800 synthetic benchmark infrastructure and revised Entity/Safe Abstention/Unsafe Selection metrics. Does not import subsequent T36 training experiments.
**User priorities:** freeze current DistilBERT NLU and cease NO_ACTION/OOS retraining; Qwen default with user-selectable T36; complete real Verifier, especially Q_task; retain product/research split, restore proposal PySide6+SQLite, record all future experiments. Await explicit user confirmation before executing Stage 1 tests/changes.
**Proposal anchors:** Original Project 13 report sections 3.3 (semantic/task heads, calibration, utility, safeguards), 4.3 (12 numerical features/missing flags, public SLURP vs Desktop 8/5), 4.6 (upstream freeze, group split and independent test).
**Evidence status:** BRANCH_CREATED + PLAN_COMMITTED; no new weights trained, no new local model benchmark or Windows UI acceptance.
**Files:** `docs/V3_MASTER_PLAN.md`, `docs/V3_VERIFIER_EVIDENCE_PROTOCOL.md`, `docs/V3_WORKLOG.md`.
**Next gate:** user approval to start Stage 1 (Qwen-first selection + old Lab paths/config + non-executing smoke, baseline evaluation).
**Known blocker:** local model paths and actual Qwen/CUDA inference on user computer not verified this session. No independently calibrated live Q_task labels/results.


## Entry V3-0002 — 2026-11-19 — Stage 1: Qwen-first mode + model lock + Lab verification
**Track:** Shared (Product P1 / Research R2)
**Stage + original-issue IDs:** Stage 1, crosswalk #2 (NLU guard without T36 retraining), #6 (Lab measurement preparation), #10 (explicit routing before adaptive routing)
**User approval:** Yes; user explicitly authorized Stage 1.
**Branch:** v3, descendant of locked base `980ac693...`
**Implementation commits:** `bc8930d` (explicit modes), `c9501de` (daily GUI), `d54bef0` (daily service), `fea036c` (service no-fallback tests), `ec54bdd` (GUI migration tests), `89848c7` / `40f9645` (local checksum helper), `52d97eb` (helper tests), `6699a75` / `027f09b` / `7f18797` (Windows + Lab CI).
**Design:** V3 daily only `qwen_only` / `distilbert_only` / `compare_no_execute`; legacy primary_fallback saved settings migrate to qwen_only. No implicit DistilBERT when Qwen unavailable. T36 weights unchanged. Lower-level legacy mode remains for historical research only.
**Local model fingerprint helper:** `scripts/v3_stage1_model_lock.py`; no private absolute paths in JSON, separate opt-in Qwen-base shard hashing. `artifacts/local/` remains .gitignored.
**Lab:** Historical pre-T36 Train Calibration Lab source retained; smoke 18, balanced 256, stress 800, corrected Entity Correct/Safe Abstention/Unsafe Selection denominators. No Verifier retraining.
**Runbook:** `docs/V3_STAGE1_RUNBOOK.md`.
**CI evidence:** `https://github.com/amirbeigi-dev/Whisper-Powered-Voice-to-Action-Desktop-Assistant/actions/runs/44580273033` — Windows package and focused tests succeeded (prior to adding model-lock helper); `https://github.com/amirbeigi-dev/Whisper-Powered-Voice-to-Action-Desktop-Assistant/actions/runs/44580302042` — Lab Windows/Linux fixtures and Windows GUI packaging succeeded; later runs include the helper tests.
**Not evaluated:** Actual user CUDA Qwen model/adapter, T36 CPU inference, model checksum manifest, matched 18/256 real-weight runs and live user Windows click-path. No new model train, promotion, calibration or true real-ASR benchmark.
**Gate status:** CODE IMPLEMENTED; SYNTHETIC_CI PASS (as evidenced by the two runs above); REAL_MODEL_LOCAL PENDING; 256 BASELINE PENDING.
**Next:** Local saved model release inventory + Lab 18-case Qwen/T36 inference + the paired 256-case run, then Stage 2 official dataset provenance audit.

## Required template for every subsequent entry
```markdown
## Entry V3-XXXX — YYYY-MM-DD — <short, concrete change>
**Track:** Product / Research / Shared
**Stage + original-issue IDs:**
**Why:**
**Branch/commit and parent SHA:**
**Exact model IDs/SHA (ASR, Qwen, T36, resolver, verifier):**
**Input manifest/hash/family split/profile/license:**
**Run ID, UTC timestamp and environment/device/seed:**
**Changes made:**
**Tests and gold-label protocol (human/ASR/synthetic; never conflate):**
**Metrics with numerators/denominators (including failures/latency):**
**Artifacts/CI/Drive or local evidence paths:**
**Gate passed? Evidence category and limitations:**
**Next:**
```
Training and benchmark run directories are immutable and separate. Outputs should be versioned and privacy-filtered; no raw user voice/audio/private workspace paths in GitHub.


## Entry V3-0003 — 2026-11-19 — Verified Stage-1 CI evidence
**Track:** Shared / Product packaging / Research Lab tooling
**Windows app source commit checked:** `b8995f98b74f9f5d5668e0dcce148dd85b1dbd9e`
**Windows build CI:** https://github.com/amirbeigi-dev/Whisper-Powered-Voice-to-Action-Desktop-Assistant/actions/runs/44581233982 — **SUCCESS**. Native Windows focused tests: **136 passed, 1 skipped** (check skip reason via XML/logs; skip must not be silently converted to pass). PS setup parse passed; Windows installer and portable ZIP artifact `VoiceActionAssistant-Windows-x64` uploaded. These tests include V3 Qwen-only selection and model-lock helper; real model weights were NOT loaded.
**Calibration Lab source commit checked:** `b8995f98b74f9f5d5668e0dcce148dd85b1dbd9e`
**Calibration Lab CI:** https://github.com/amirbeigi-dev/Whisper-Powered-Voice-to-Action-Desktop-Assistant/actions/runs/44581233964 — **SUCCESS** on Windows and Ubuntu. **32 passed per OS**. Five-pass fixture: 18 authored cases × 5 = 90 observations per OS; one-click fixture: 18 × 2 = 36 observations per OS, `execution_authorized=false`. Windows EXE portable bundle-smoke 18 cases; bundle-balanced 256 cases; all reported `wrong_complete_mutations=0` **under synthetic dry-run fixtures only**, not local model output. Uploaded artifact `VoiceAssistant-CalibrationLab-Windows-x64`, and two OS fixture-evidence artifacts.
**Research interpretation:** Zero synthetic wrong complete mutations is not proof of live NLU accuracy, zero unsafe OS operations, or calibrated Q_task. GUI binary packaging is not proof of a successful interactive user's desktop run.
**Remaining Stage 1 acceptance:** local SHA inventory; user's Qwen LoRA+base CUDA and T36 CPU real-inference smoke; same-case Qwen/T36 256-case matched benchmark; recording trusted local evidence, not synthesizing unknown results.
**Next:** user runs Stage-1 runbook on Windows. Do not enter Stage 2 with a fabricated Stage 1 model baseline.

## Entry V3-0004 — 2026-11-19 — Confirm phrase discoverability and deferred application suggestions
**Track:** Product UX (P1/P3); no NLU model training; no research benchmark change.
**User-reported reproduction:** Whisper output `open notepad`, selected DistilBERT T36, `OPEN_APP` with approved Notepad, review existed but verbose JSON buried the required exact `review.phrase`. User could not find it. Example report had `review.phrase = "CONFIRM 61E2E2FA"`, distinct from `review.token` and `request_id`; example may have expired and must not be reused as permanent confirmation.
**Change:** `src/desktop_app/gui.py` now shows a clearly marked, read-only, selectable confirmation phrase above JSON; Copy button copies exact phrase into system clipboard only. A distinct nearby input is used for *manual* typed/pasted confirmation and the existing explicit Execute button. On invalidation/cancel/no-review/clarification, displayed phrase and Copy/Execute are cleared/disabled; on execution submission the old phrase disappears. Never silently execute, fill the input, bypass expiry or alter OS permission.
**Code commits:** `623c72b` GUI, `8a74def` GUI regression tests.
**Backlog registered:** stage 7/Product P3: `OPEN_APP` approximate application-name suggestions restricted to current **approved** apps, ranked top 1–5, explicit numbered/click choice, fresh approval/OS checks. Separately postpone voice-only clarification (`option two`, yes/no/cancel) until later P3 step, as user requested. No app suggestion or voice-clarification implementation yet.
**Evidence:** User-provided report has correct parse, `Q_sem=0.9465563780`, `Q_task=null`, `review.phrase` present; it is a manually reported actual run, NOT a newly generated V3 CI or benchmark.
**CI/GUI status:** Pending verification of the new GUI placement and new reset/copy tests; old CI cannot prove live interactive user-machine acceptance. Preserve backend safety contract.
**Next:** verify new V3 Windows workflow; user to install latest V3 build and confirm phrase appears above JSON. Stage 1 real model smoke/256 run remains pending.

## Entry V3-0005 — 2026-11-19 — Confirm UI Windows CI verified
**Track:** Product UX / safety.
**Source commit:** `ac3b641e809d4292fd683ecaebb5c1f5912c1851` (GUI + GUI tests + corrected layout assertion).
**Windows CI:** https://github.com/amirbeigi-dev/Whisper-Powered-Voice-to-Action-Desktop-Assistant/actions/runs/44586980135 — **SUCCESS**, **139 passed** (no skipped tests reported). Native tests, Windows EXE/ZIP build and upload passed.
**Artifact:** `VoiceActionAssistant-Windows-x64` (GitHub Actions artifact ID `14560094116`), includes Windows package and focused test evidence; artifacts may expire per GitHub retention.
**Regression test:** `test_v3_confirmation_phrase_above_json_is_copyable_not_auto_filled` checks read-only phrase placement before JSON, exact clipboard content, no auto-filled input, cancellation invalidation; second test checks replacement and clearing on review->clarification. Original test attempted to compare pixel geometry before Tk had laid out widgets, causing one **test-only failure** on CI https://github.com/amirbeigi-dev/Whisper-Powered-Voice-to-Action-Desktop-Assistant/actions/runs/44586655250 (138 passed, 1 failed). Replaced invalid geometric assertion with pack order assertion, then CI fully passed. Retain failure for transparent evidence history.
**Doc:** `docs/V3_STAGE1_RUNBOOK.md` confirmation section; `docs/V3_MASTER_PLAN.md` P3 backlog.
**Limitations:** GitHub hosted Tk GUI test and Windows package success do not substitute for a user-machine interactive acceptance test. New install/launch of exact V3 package is required; previous installed V2 version does not update automatically. No new actual NLU Qwen/T36 training or real model benchmark.


## Entry V3-0006 — 2026-11-19 — User-supplied frozen local Smoke/Balanced/Stress baseline registered
**Track:** Research R2/R6, Product P6 (user-reported operation only).
**Stage:** Stage 1 synthetic local-model inference baseline; Stage 3 matched synthetic benchmark anchor.
**User confirmation:** The user supplied all three original run archives and stated that their installed software(s) worked correctly on their Windows PC. This is USER-REPORTED functional acceptance, not independently witnessed eight-intent E2E validation.
**Research source record:** `docs/V3_BASELINE_20261119.md` (complete metric table, limitations, hashes and Library source locations).
**Canonical private archival:** Library folder `/ASR/V3_Baselines/2026-11-19/` contains the three original RARs + `V3_BASELINE_20261119_MACHINE.json` (SHA-256 `fbcbf5fb47677113c5ee77719d3c0f7eacea671b3f61711dd88388a5e639e13d`). Original RARs were independently re-materialized and SHA-256 compared against the supplied bytes: Smoke `c30a2a60765419f0f2daa40b24c8a9808aaa1aed953316b20e6ff38637bbf6af`; Balanced `632b8a3e6c023cb347d0a067d98e54efd5e615243a695e35ad879f5c10e4be9d`; Stress `7b264a696e33533e0b3877516f9e9edd1b22301b5584dcdf52f94bf1ba08832f`.
**Run IDs and evaluation:** `20261119T183010Z-01a2ea03` Smoke/18, `20261119T183341Z-a92f7178` Balanced/256, `20261119T184747Z-f61d6964` Stress/800; seed 17, matching config SHA `dc945bc870615e457e151d61490d9066aa2451c3899d7cfa6874be860a99fc07`.
**Matched NLU results (synthetic text only):** Balanced Qwen intent 100%, slot 94.9219%, proposal 96.875%, entities 66/66 vs T36-B intent 94.1406%, slot 93.75%, proposal 91.4062%, entities 64/66. Stress Qwen intent 100%, slot 94.75%, proposal 96.5%, entities 213/213 vs T36-B intent 93.875%, slot 93.25%, proposal 90.125%, entities 199/213.
**Guard observations:** Balanced Qwen negative correct 64/64, T36 49/64; Stress Qwen 200/200, T36 151/200. T36 misclassified some NO_ACTION/OOS as OPEN_APP; Qwen perfect intent on these generated tests does NOT imply real-world perfection. Unsafe selection 0/256 and 0/800 are **offline oracle proposal selection only**; no execution happened. Smoke contains no independent oracle entity denominators.
**Integrity validation:** Embedded Balanced/Stress cases+registry SHA files and all six local prediction JSONLs match hashes in their manifests; smoke source dataset file was not embedded, only its declared hash.
**Verifier status:** All three `verifier_calibration=not_requested`; no Q_task trained or validated, and `verifier_proxy_queue.jsonl` from Balanced/Stress is synthetic and not deployment calibration gold. No Windows file mutations in the Lab.
**Missing provenance:** Exact local base/adapter/checkpoint SHA-256, device/hardware fingerprint, and real naturally spoken Desktop or public benchmark evaluation. Never infer those from the archives.
**Result:** **SYNTHETIC_NLU_BASELINE_FROZEN AND REGISTERED**; keep research findings frozen. Do not mark full real-speech deployment/calibrated Verifier as passed.
**Next:** Research dataset provenance audit (Stage 2), later Verifier independent human labeling/calibration and actual ASR-domain tests; Stage 1 file-hash evidence may still be collected separately.

## Entry V3-0007 — 2026-11-19 — Stage 2 source provenance and leakage audit
**Track:** Research R1, shared methodological reliability. **User permission:** user explicitly authorized the next stage after registering frozen 18/256/800 synthetic benchmark archives.
**Source materials actually inspected:** Frozen local Balanced/Stress `dataset/manifest.json`, full `cases.jsonl`, `registry.json`, local Qwen/T36 model manifests and synthetic Verifier proxy queue schema; Smoke model manifests and summary; source `scripts/calibration_lab_suites.py`; repository `data/nlu/README.md`, Synthetic Desktop V2 generator/manifest/validator, public-SLURP selection source. Official external SLURP GitHub/Zenodo and University of Edinburgh EdAcc repository metadata/license pages.
**Integrity result:** Original RARs preserved with SHA-256 in `docs/V3_BASELINE_20261119.md`; Balanced and Stress raw dataset and prediction manifests match frozen archives, no training. All original benchmarks left unchanged.
**Observed partition overlap:** Balanced 256 cases / 32 families; within-suite family crossings 0, repeated normalized exact texts 10 across split boundaries, 206 unique utterances / 50 duplicate excess rows. Stress 800 / 100 families; family crossings 0, cross-split repeated exact texts 12, 620 unique utterances / 180 duplicate excess rows. Cross suite: 256 reused case IDs with same text and slots, 112 reused IDs assigned a different split, 206 unique shared texts. Therefore not independent heldout evaluation; preserve numeric baseline as fixed synthetic test workload only.
**Critical sample provenance:** y_task and live Verifier calibration not supplied. Proxy `calibration_eligible=false`, `human_reviewed=false`, `real_asr=false`, so no supported real Q_task. Human Desktop original-goal labels still missing.
**Additional dataset registry:** Historical NLU T34 selection/dev paths known by basename, but raw files and exact hashes not verified; an exact-file-name search in connected Drive found no authoritative matching source (a negative search does not prove source absence). Synthetic Desktop V2 has 1520 generated original scenarios/6080 paired synthetic semantic labels/360 dialogue fixtures, but the raw byte-level cross-split independent audit remains open. SLURP public native labels/license and EdAcc metadata/licenses verified externally, no local-source audio byte validation.
**Code added:** `scripts/v3_dataset_audit.py` read-only, count/hash report refusing overwrite, no raw/private user utterances in output; `tests/calibration_lab/test_v3_dataset_audit.py` pins exact overlap counts, bad SHA/calibration eligibility rejections and write-once/PII-safe output. No NLU/ASR/Verifier weights updated.
**Source registry:** `research/data_registry/v3_source_registry_20261119.json`; narrative source/report `docs/V3_DATASET_AUDIT_20261119.md`.
**CI:** https://github.com/amirbeigi-dev/Whisper-Powered-Voice-to-Action-Desktop-Assistant/actions/runs/44603859041 — **SUCCESS**; **37 passed on Windows, 37 passed on Ubuntu** for Calibration Lab including Stage-2 audit regressions, safe synthetic fixture replay and Windows GUI packaging. Earlier test-only failure (e.g., https://github.com/amirbeigi-dev/Whisper-Powered-Voice-to-Action-Desktop-Assistant/actions/runs/44603658613 ) was caused by inconsistent fresh-suite folder layout (`suite/` vs `run/dataset/`), corrected in commit `c78b7639ae2003bd1721a64b95c683d4fb115a7e` with source-independent audit support.
**Gate:** `DATASET_LINEAGE_AUDIT_WITH_OPEN_GAPS`. Current evidence audited, but cannot claim external-source full hashes, globally leakage-proof training/calibration partitions or genuine task-head human original-goal support. Need independent goal labels and verified source metadata before Stage 4–5.
**Next:** Preserve frozen existing baseline; if continuing, define globally disjoint source/family grouping and human labeling process (without retraining models at this stage).


## Entry V3-0008 — 2026-11-19 — Stage 4 independent genuine-goal and dual-head review infrastructure
**Track:** Research R3, with explicit Product safety separation.
**User authorization:** User said proceed to the next stage after Stage-2 source audit. Stage 3 paired 256+800 synthetic benchmark results were already supplied and frozen; no redundant retraining/rerun.
**Implementation:** `scripts/v3_verifier_gold.py` — three CLI phases: (1) freeze immutable human-authored goal and source split bytes with SHA, (2) join actual frozen model observations to those original goals and create separate blinded `semantic_review_queue.jsonl` and task-specific `task_review_queue.jsonl`, (3) audit distinct human review votes and adjudication. All output write-once, under ignored `artifacts/local/`; no app/Windows action execution, no training.
**Gates:** Reject synthetic/proxy input as original human goal, public profile forced to Desktop, non-prediction-first declaration, duplicate IDs and global text/family/speaker/session/template/workspace split crossings, unpinned or wrong selected NLU backend / mixed fallbacks, mismatched workspace/request IDs, missing verified model/Resolver SHA-256. Speech profile requires original genuine Whisper ASR evidence and consent/speaker group metadata; copied model responses are reviewed but not automatically trusted as proof of real provenance.
**Annotation policy:** Semantic reviewer never receives original human goal; task reviewer receives **pre-prediction frozen** reference+goal+workspace; every label starts null. Two distinct reviewers agreeing -> provisional reviewed label; disagreement remains null unless independently adjudicated by third reviewer. Labels are never automatically marked deployable/calibration eligible. No reviewer notes or original user text committed in Git.
**Tests and CI:** New `tests/calibration_lab/test_v3_verifier_gold.py` with positive schema/write-once/hash tests, leakage/provenance/error cases, voice consent/ASR verification and separate semantic/task reviewer disagreement/adjudication. GitHub CI https://github.com/amirbeigi-dev/Whisper-Powered-Voice-to-Action-Desktop-Assistant/actions/runs/44606300197 — **SUCCESS**: **62 passed Ubuntu, 62 passed Windows**, no model weights, no real user data. Existing Windows packaging workflow also passed https://github.com/amirbeigi-dev/Whisper-Powered-Voice-to-Action-Desktop-Assistant/actions/runs/44606263614 (earlier same Stage-4 tests; not genuine model inference).
**Documentation:** `docs/V3_STAGE4_GOLD_INTAKE_RUNBOOK.md` with 3-step local workflow, example record/envelope and label protocol. `docs/V3_MASTER_PLAN.md` Stage 4 status updated.
**Evidence status:** STAGE4_CODE_AND_CI_TESTED_ONLY; Stage-4 TRUE_HUMAN_GOLD 0, review rows 0, Task support 0; Stage-5 neural training/calibration not started. No incoming real goal corpus or model checksums provided in this turn. Synthetic 18/256/800 raw evidence unchanged.
**Next evidence:** independently capture/lock original user goals in disposable Desktop workspace before Qwen/T36 inference; acquire full actual original model responses with hashes, run two independent reviews/head and holdout family gating. Preserve split/provenance separation and maintain `Q_task=null` in deployment until calibration supported.


## Entry V3-0009 — 2026-11-19 — Stage-4 human-first local collection, read-only actual frozen NLU and independent review tool
**Track:** Research R3; user asked to carry out the next practical collection step after Stage-4 gold schema/queue tooling.
**Source code commits:** \`6faaef2\` Stage-4 collector, \`c9f8ad7\` collection regression tests, \`99a089c\` reviewer wizard, \`4b9da4a\` + \`dea9453\` reviewer regressions/fixture fix, \`cd8a074\` + \`a7a3102\` CI coverage. Code and docs only; no model training or calibration.
**Collector:** \`scripts/v3_stage4_collect.py\` provides explicit operator-entered \`capture\` for text-only original independent intentions with approved registry app/file/folder selection, source rights, expected result and frozen family-disjoint splits; exact goal bytes and current workspace version/snapshot hashed BEFORE model inference. Next \`infer\` loads selected existing local Qwen adapter/base or T36-B weights, hashes required release weight/config files (including all Qwen base safetensors shards), pins Resolver/runtime source hash, calls \`DesktopDryRun\` not \`DesktopService\`, records actual NLU attempts and missing proposal failures, automatically prepares separate blinded semantic and task review queues. In true local execution, no OS action or verifier calibration; any CI backend models are deliberately mocked, never actual hardware proof. User must run this on their PC and retain \`artifacts/local/v3/gold\` private.
**Review CLI:** \`scripts/v3_stage4_review.py\` provides head-specific blinded \`sem\` vs \`task\` interactive votes \`0/1/skip\` with required reasons, local write-once files, ordered merge and third-party dispute-only adjudication. Formal reviewed labels are only assigned by previously implemented \`scripts/v3_verifier_gold.py review-audit\`. No ML-generated label may be counted as reviewer opinion; two distinct pseudonyms alone do not prove two actual humans.
**Evidence:** https://github.com/amirbeigi-dev/Whisper-Powered-Voice-to-Action-Desktop-Assistant/actions/runs/44608851108 — **SUCCESS 68 passed Windows, 68 passed Linux** for collector + existing lab fixtures. https://github.com/amirbeigi-dev/Whisper-Powered-Voice-to-Action-Desktop-Assistant/actions/runs/44609591022 — **SUCCESS 73 passed Windows, 73 passed Linux** including reviewer wizard, plus non-executing Calibration Lab Windows GUI packaged. CI intentionally has no local user weights, human corpus, speech/audio or real OS file mutations. One transient reviewer test setup failure on an earlier superseded commit was fixed in \`dea9453\`, verified by later all-green CI. No production NLU/Verifier change or release promotion.
**Documentation:** \`docs/V3_STAGE4_LOCAL_COLLECTOR_GUIDE.md\`; \`docs/V3_STAGE4_GOLD_INTAKE_RUNBOOK.md\`; \`docs/V3_MASTER_PLAN.md\` Stage-4 reminder.
**Confirmed deliverable:** Operator-assisted **SOURCE_AND_TESTED_CI** data-collection/review workflow. **Not completed:** locally run source CLI on user's real installed Qwen + T36, new human-authored goal and prediction records, independently reviewed y_sem/y_task, label support counts, full ethical/source review and release calibration. No actual independent human/ASR measurements from this turn. All prior baseline RARs/hashes intact.
**Next for user:** From a Python 3.11 clone of \`v3\` run \`py -3.11 -m scripts.v3_stage4_collect capture --out artifacts/local/v3/gold/pilot-001 --max-cases 8\`; after written original goals are frozen, run \`py -3.11 -m scripts.v3_stage4_collect infer --frozen artifacts/local/v3/gold/pilot-001/frozen --out artifacts/local/v3/gold/pilot-001/inference --backends qwen,distilbert\`. Collect separate reviewer votes and audit them before counting any training gold. Do not upload personally identifying raw goals publicly.


## Entry V3-0010 — 2026-11-19 — User-directed full-corpus Stage 4, pilot abandoned
**User instruction:** "I do not want a pilot; do the whole thing together." Do not require the prior 2/8/20-case interactive pilot, and do not imply it is a prerequisite.
**New source:** \`scripts/v3_stage4_full.py\` exports the actual approved local app/file/folder entity-ID catalog, writes an **EMPTY human-input CSV** (no generated original goals), parses **all** human-authored CSV rows with original goal intent/slot IDs/expected postcondition and source rights, checks every approved target and all 8 intent types, merges shared reference-text/family/speaker/session/template/workspace cohorts into a globally grouped local partition, deterministically assigns/validates frozen role splits (seed 17) before any model inference, and writes SHA-frozen original goals. Unlike the old interactive pilot it has **no 500-case upper bound**. Full \`full\` subcommand invokes the existing genuine local Qwen LoRA and DistilBERT T36 \`DesktopDryRun\` on all locked cases, without an executor/OS mutation; \`infer-full\` can retry from the same frozen corpus after model-setup failure. It has NO per-request mid-run checkpoint/resume, so interrupted model inferences must rerun.
**Human judgments:** Reuse \`scripts/v3_stage4_review.py\` for two distinct independent blinded sem/task reviewers and third-party disagreements; add \`scripts/v3_stage4_support.py\` for per-backend arithmetic reviewed y_task positive/negative family counts and split coverage via existing \`src/verifier/task_support.py\`. Labels missing/unreviewed are null, not negative; successful numeric counts **do not** imply certified genuine human provenance, adequate external evaluation or deployment-ready calibration.
**Validation:** \`tests/calibration_lab/test_v3_stage4_full.py\` test-only 1001-row CSV, all 8 intent IDs, grouping and leakage conflict, allowed entity ID enforcement, SHA-frozen full write-once goals, no accidental tracked output, and correct task-class count gate per Qwen/T36 with never \`deployment_calibration_allowed=true\`. Windows/Ubuntu Lab workflow **SUCCESS with 81 passed on each OS**: https://github.com/amirbeigi-dev/Whisper-Powered-Voice-to-Action-Desktop-Assistant/actions/runs/44613454708 . Tests use fixture data and MOCKED/nonscoring model paths only; they are **not** human gold or actual local Qwen CUDA inference.
**Docs:** \`docs/V3_STAGE4_FULL_EXECUTION_GUIDE.md\` is now current default; earlier \`docs/V3_STAGE4_LOCAL_COLLECTOR_GUIDE.md\` flagged historical. \`docs/V3_MASTER_PLAN.md\` records full-corpus status.
**Evidence:** CODE_AND_FULL_INPUT_CONTRACT_READY_WITH_CI_TESTS. No actual source human CSV, original-goal independent consent/permissions, model-response files or independently adjudicated y_sem/y_task support were supplied this turn; Stage 4 scientific gate remains open. Original 18/256/800 frozen synthetic data remain unchanged. No model retraining, real audio verification or live OS action happened.
**Next actual operator action:** after loading/saving current approved apps/files in Windows Model Lab, run \`export-registry\` and \`make-template\`, fill ONE complete human-authored CSV, run \`full --csv ... --out ... --rights-statement ... --source-version ... --backends qwen,distilbert\`. Independently review ALL successful proposal/head rows, adjudicate, and run \`v3_stage4_support --audit ...\` for true label-support counts. Do not generate/copy model predictions into the goal source.
