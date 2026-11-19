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
