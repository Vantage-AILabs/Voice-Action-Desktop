# V3 Master Plan — Product + Research (Single Source of Truth)
Date: 2026-11-19 (Europe/Istanbul)
Status: STAGE 4 FULL-CORPUS COLLECTION/REVIEW TOOLING TESTED (2026-11-19); pilot superseded on user request; actual human dataset, local inference and dual human review still required
Branch: `v3`
Branch start SHA: `980ac693806c1e9cb364c901c068e0167816bcd1`
Upstream base: `feature/voice-assistant-v2-product-research`; v3 includes the prior Calibration Lab and corrected benchmark/Entity metrics, but starts before later Train-T36 work.
Repository: https://github.com/amirbeigi-dev/Whisper-Powered-Voice-to-Action-Desktop-Assistant

## User-approved strategic decisions (2026-11-19)
1. Stop all additional `DistilBERT` joint-NLU retraining/negative-optimization on `NO_ACTION` and `OOS` (T37–T40 are archive-only). Do **not** remove these two labels, and do **not** remove safety tests.
2. Freeze `DistilBERT T36-B` as a manually selectable NLU baseline. Make `Qwen3-4B-Instruct-2507 + existing LoRA` the default production NLU. Users can select Qwen or DistilBERT at any time. Explicitly track backend per request; do not silently mix incompatible confidences.
3. Keep the existing Whisper ASR, resolver, safe executor and confirmation mechanism. Model/research confidence NEVER grants operating-system execution privileges.
4. Complete the independent dual-head Verifier per original university proposal; `Q_sem` and `Q_task` are different targets. No claim of valid live `Q_task` while supporting labeled errors/calibration are missing.
5. Use the **pre–Train T36** Calibration Lab release (snapshot `980ac693`, includes the 18/256/800 synthetic suites, read-only inference and corrected entity-denominator metrics), not the later T36 Train tab.
6. Separate Product acceptance and Research evidence. All further changes go on `v3`; leave V2 branches, `main`, training releases and raw datasets unchanged unless a later explicit approval says otherwise.
7. User explicitly approved Stage 1 on 2026-11-19. V3 Qwen-first runtime, no-silent-fallback selection and earlier Calibration Lab were implemented and CI-tested. The actual user's Qwen/T36 weight-loading, local model checksum manifest, 18-case real-inference smoke and paired 256-case baseline are **NOT VERIFIED** until local evidence is supplied.

## Two independent deliverable tracks
**Product:** P1 manually selectable Qwen/DistilBERT and Qwen default; P2 correctly wired/re-scored verifier; P3 bounded smart + voice clarification; P4 SQLite registry and snapshot versioning; P5 professional PySide6/Qt GUI (original proposal); P6 actual Windows real-model 8-intent end-to-end acceptance, file postconditions, safety; P7 versioned installer/portable release and user docs.

**Research:** R1 provenance/license/split/leakage audit for public and custom data; R2 frozen matched Qwen vs T36 inference; R3 independent original-goal/semantic verifier gold corpus; R4 dual-head training/ablations; R5 separate calibration, utility and risk–coverage validation; R6 public real-audio ASR/SLURP/EdAcc + independent Desktop + 256/800 synthetic stress (never conflate); R7 final controlled ablations, statistical limits and report.

## Ordered stage gates (execute only after user confirmation)
| Order | Work | Track | Evidence to close |
|---|---|---|---|
| 1 | Pin releases; switch default Qwen; verify per-request manual NLU modes; configure earlier Calibration Lab and smoke | Shared/P1/R2 | Exact branch/weight/config SHA, actual model load logs, smoke JSON/CSV, failure handling and safe no-execute |
| 2 | Audit official datasets, adapted mappings, lineage and fixed train/dev/test/fit/calibration partitions | R1 | `data_manifest`, source/license URL, exact hashes, mapping decisions, leakage checks and gold review protocol |
| 3 | Run both frozen models on *identical* 256 balanced and 800 synthetic stress cases | R2/R6 | Independent backend metrics, per-intent, Entity Correct/Safe Abstention/Unsafe Selection, latency, CSV, no training |
| 4 | Collect genuine upstream proposal errors + independent original-goal labels, support masks and family-disjoint splits | R3 | reviewed labeled row schema, annotation guide, agreement/adjudication, profile-specific class balance |
| 5 | Train `Q_sem`/`Q_task` and controls; calibrate per supported profile; compute Brier/ECE/risk–coverage/utility | R4/R5 | pinned checkpoint, trained vs fallback branch, separate temperature/policy/held-out results, tested support gate |
| 6 | Re-score modified proposals after clarification; preserve request/workspace/proposal fingerprint binding | P2 | `Q_sem` and eligible `Q_task` from NEW proposal only; null with reason on unsupported data; regression tests |
| 7 | Smart/Strict + spoken clarification for bounded reply choices, with no unreviewed execution | P3 | tests for yes/no/cancel/option two, ambiguity, stale state, two-turn cap, wrong suggestion |
| 8 | Replace Tkinter GUI with PySide6; introduce versioned SQLite approval/alias/entity registry | P4/P5 | migrations, fallback/upgrade and interactive Windows acceptance; no migration breaking V1 settings |
| 9 | Complete Windows real microphone/text 8-intent and adverse-case acceptance, measured latency and release | P6/P7 | disposable workspace, postcondition manifests, Windows runner + *separate* local-user acceptance, signed release hashes |
| 10 | Controlled ablations, public-profile benchmarks, limitations and scientific final report | R6/R7 | comparison table with correct domains/denominators, refs, code/weight/data/run hashes, reproducible report |

## Crosswalk: all 12 original pending issues
| # | Original item | V3 lane/stages | Current evidence/status as of plan |
|---|---|---|---|
| 1 | Benchmark/Entity Metrics correction | R2/R6, 3/10 | Corrected in old Lab; needs use in final independent runs |
| 2 | NO_ACTION/OOS improvement | P1/P6, 1/9 | NLU retraining stopped; keep fail-closed checks, Qwen and T36 negative test cases |
| 3 | Dedicated verifier dataset | R3, 4 | Proxy queues exist only; independent gold still needed |
| 4 | Verifier after clarification | P2, 6 | Old scores invalidated; new neural scoring still not connected |
| 5 | Verifier retraining/calibration | R4/R5, 5 | Model/training routines exist; unsupported real `Q_task` and unvalidated live policy |
| 6 | Stress 800 | R2/R6, 3 | Suite exists; paired real-weight Qwen/T36 run pending |
| 7 | Smart clarification | P3, 7 | Partial implementation; measure unnecessary questions and safety |
| 8 | Voice clarification | P3, 7 | Not confirmed live; must test speech replies |
| 9 | Full eight-intent E2E | P6, 9 | Partial user success, incomplete eight-intent local evidence |
| 10 | Adaptive routing | P1/R7, 1/10 | Explicit manual switch first; optional auto-routing only after bounded comparative benefit, never required for V3 completion |
| 11 | Research and ablation | R1–R7, 2–5/10 | Dispersed synthetic reports; freeze controlled protocol |
| 12 | Final GUI and Windows release | P4/P5/P7, 8/9 | Tkinter/installer exist; proposal-target PySide6/SQLite and final acceptance pending |

## Original proposal invariants
- Public SLURP uses its own scenario/action/entity label profile; Desktop uses eight intents and five slot roles. Do not deceptively relabel unrelated public intents as desktop commands.
- Separate synthetic experiments from naturally recorded real speech and real-world deployment claims.
- Verifier Semantic labels: proposal vs **observed recognized text**. Verifier Task labels: genuine frozen upstream proposal vs **independently recorded original goal**, including intended entity IDs/workspace state. Never inject original goal as runtime feature. Artificially mutated proposals may support semantic training only under the original proposal.
- Verifier architecture: DistilBERT text h(128) and 12 numeric values + 12 missing masks -> u(128); semantic sigmoid(h); task sigmoid(MLP([h,u,h*u])); separately missing-label masked BCE.
- Task release support: per profile, reserve >=100 correct and >=100 incorrect requests, combined temperature+policy >=100 each, >=30 distinct families per outcome on each criterion, both labels represented in calibration partitions; otherwise fall back to validated semantic policy or hard rules. These are proposal-defined gates, not current achievements.
- At most two clarification turns. No `NO_ACTION` or `OOS` execution; no irreversible action without preview/confirmation and fresh OS-native checks.

## Evidence and workflow policy
A stage is NOT marked complete until evidence exists. Every run retains: UTC timestamp/run ID, git SHA/branch, model and adapter checksums, code/config/environment versions and seed, input hashes and split/family IDs, reviewer/annotation provenance and license, metrics denominators, p50/p95 latency, failures, acceptance gate, known limitations, and output artifacts.
Separate statuses: PLAN, CODE, TESTED_CI, MODEL_RUN_SYNTHETIC, VERIFIED_HUMAN_GOLD, WINDOWS_REAL, CALIBRATED_HELDOUT, RELEASED.
Synthetic fixture pass != model accuracy. CI package pass != live Windows acceptance. Human original-goal labeling != automatically requiring a new volunteer/microphone.
Use `docs/V3_WORKLOG.md` for entries and `docs/V3_VERIFIER_EVIDENCE_PROTOCOL.md` for gold-label design. Never overwrite earlier run directories or secretly modify source data. Commit each source change to v3 with an evidence link/commit and update stage statuses.

## Stage 1 implementation notes (2026-11-19)
- Delivery runbook: [V3_STAGE1_RUNBOOK.md](V3_STAGE1_RUNBOOK.md).
- Local model hash helper: `scripts/v3_stage1_model_lock.py` — writes only under ignored `artifacts/local/` unless the user chooses a different path; it does not run inference.
- Daily NLU `qwen_only`, explicit manual `distilbert_only`, read-only `compare_no_execute`. Legacy `primary_fallback` still exists in lower-level research API but is migrated to Qwen-only inside V3 DesktopService and GUI.
- Latest CI outcomes and local Windows acceptance are tracked separately in `docs/V3_WORKLOG.md`. Stage 1 must not be checked off as real-model validated solely because CI passed.

## V3 GUI feedback and deferred capabilities — 2026-11-19
**Immediate Product UX fix, implemented on v3:** The exact executor-issued `review.phrase` (for example `CONFIRM 61E2E2FA`) must appear in a prominent selectable, copyable field **above** verbose observation JSON, with a Copy button and a separate typed/paste confirmation input. Display must clear when an observation is invalidated, cancelled, replaced by a clarification or already submitted. **No automatic confirmation, clipboard-triggered execution, bypass of token expiry or verifier privilege escalation.** User feedback: earlier phrase was hidden around line 251 of a ~500-line JSON dump.
**Deferred P3 / stage 7 — near-name APP suggestions:** If an `OPEN_APP` request mentions an unknown or misrecognized application (e.g., slight name/ASR misspelling), show up to 5 close matching **installed and user-approved** applications, ordered by grounded name/alias similarity with clear numbering and names. Users select `option one/two` or click the desired option. Do not automatically launch a fuzzy match, include unapproved apps, infer missing permissions or skip confirmation; rebind selected app and recheck current approval/inventory.
**Deferred P3 / stage 7+ — voice-only clarification:** Support spoken `option two`, `yes`, `no` and `cancel` via Whisper without requiring typing for clarification answers. Keep bounded dialogue and exact confirmation/approval safety; do not implement this during the current confirmation visibility fix.
No implementation of app suggestions or spoken-only clarification is claimed at the time of this note.

## Stage 1/3 Research baseline registration (2026-11-19)
- Three actual user-local NLU inference replay archives are **frozen as the V3 synthetic baseline**: smoke 18, balanced 256, stress 800. See [V3_BASELINE_20261119.md](V3_BASELINE_20261119.md) and Worklog Entry V3-0006.
- Original RARs + machine-readable metrics registry stored in persistent Library folder `/ASR/V3_Baselines/2026-11-19/`; all three original RAR SHA-256 values verified against re-materialized stored bytes. GitHub documentation is committed on `v3`; this does NOT change ChatGPT Project Files membership.
- Qwen remains the product default, manually selectable T36-B remains frozen; no NLU retraining. Benchmark controls and the holdout claims remain source-domain scoped (synthetic text, zero real ASR). Q_task and Verifier calibration were **NOT** run in these archives.
- Product note: user reports both desktop software programs working correctly. Mark `USER_REPORTED_WINDOWS_OK` only, not independent eight-intent Windows postcondition acceptance.
- Stage 1 **synthetic NLU smoke and paired baseline evidence accepted**; individual model weight hashes/hardware fingerprint and natural spoken-command validation remain open gates. Do not silently mix these into a claimed completed public/real ASR benchmark.

## Stage 2 actual dataset audit checkpoint — 2026-11-19
- User authorized progress after submitting Smoke 18 / Balanced 256 / Stress 800 local NLU results, preserved as `docs/V3_BASELINE_20261119.md`.
- Report: [V3_DATASET_AUDIT_20261119.md](V3_DATASET_AUDIT_20261119.md).
- Machine-readable provenance/license registry: [research/data_registry/v3_source_registry_20261119.json](../research/data_registry/v3_source_registry_20261119.json).
- Reusable hash and leakage checker: `scripts/v3_dataset_audit.py` and `tests/calibration_lab/test_v3_dataset_audit.py`; Windows/Linux Calibration Lab tests passed, see Worklog entry.
- **Major finding:** 256 Balanced case IDs and texts recur in Stress; 112 have a different split. Exact text reappears across within-suite splits (Balanced 10 unique strings, Stress 12) despite family-disjoint grouping. Do not claim independent, leakage-free test; keep the original baselines unmodified.
- Source metadata checked for SLURP text/audio and EdAcc license/profile; historical T34/Dev data are documented in `data/nlu/README.md` but not independently accessed/verified. This audit is a **research provenance accomplishment with missing-source gates**, not a valid `Q_task` training or deployment calibration.
- Stage 2 R1 evidence type: `DATASET_LINEAGE_AUDIT_WITH_OPEN_GAPS`. Stage 3 matched synthetic runs have already been received but require no additional retraining; Stage 4 original-goal human-gold preparation should wait for globally disjoint group design and verified sources.

## Stage 3 and 4 execution checkpoint — 2026-11-19
**Stage 3 / matched synthetic NLU results:** This step has already been fulfilled as a **frozen synthetic-text performance baseline** via the original local Smoke 18, Balanced 256 and Stress 800 Qwen/T36-B inference archives; see `docs/V3_BASELINE_20261119.md`. No retraining/re-run needed for the same source-domain measurement. Because Balanced is contained in Stress and 112 shared cases switch partition roles, this benchmark is *not* evidence of leakage-free external test, independent natural audio or calibrated Verifier. Do not promote it to those claims.

**Stage 4 / real-gold readiness:** User instructed us to proceed. **CODE + CI TOOLING IMPLEMENTED**:
- `scripts/v3_verifier_gold.py` freezes independently human-authored original goals and global family/text/speaker/session/workspace split assignment **before genuine model inference**, writing SHA-locked files under `artifacts/local/`.
- Requires actual Qwen/T36 Desktop observation + matching request/workspace IDs, successful selected backend invocation, verified pinned SHA-256 declarations; prohibits synthetic fixture/fallback and spoofed unreviewed gold from the true review pipeline.
- Produces two non-executing blind reviewer queues: semantic reviewer sees only observed text and proposal; task reviewer additionally sees the frozen independent original goal. Labels are initially null and `calibration_eligible=false`.
- Two distinct reviewers must agree; disagreement needs a third adjudicator; only reviewed labels are emitted. Nothing trains a model, calibrates confidence or executes Windows actions here.
- `tests/calibration_lab/test_v3_verifier_gold.py` and multi-platform Calibration Lab CI verify input corruption, real-producer evidence shape, privacy blindness, split leakage and adjudication logic.
- Practical guide: `docs/V3_STAGE4_GOLD_INTAKE_RUNBOOK.md`.
- **Stage 4 remains OPEN:** no new human original goals, two-reviewer labels, genuine model-response JSONL/weight SHA evidence or Task positive/negative support were supplied. Only the **tooling gate** is achieved; there are **zero real approved gold rows** and no supported deployed `Q_task` yet. Original synthetic baselines unchanged.


## Stage 4 next-action delivery — 2026-11-19
- **Usable CLI workflow shipped:** \`scripts/v3_stage4_collect.py\` with explicit human-original \`capture\` (approved entity choice + pre-prediction SHA-freeze) and \`infer\` (actual local selected Qwen/T36-B, **DesktopDryRun only**, full base/adapter/weight checksum inventory, workspace lock and missing-proposal records). No automatic model fallback or OS action. No Whisper audio: this initial human-authored pilot is text-only.
- **Manual human reviewer wizard shipped:** \`scripts/v3_stage4_review.py\` separate blind \`sem\` and original-goal-aware \`task\` reviewers, 0/1/Skip, write-once votes, ordered merge, third-party dispute adjudication via \`scripts/v3_verifier_gold.py review-audit\`.
- Detailed one-copy-paste Windows operator guide: [V3_STAGE4_LOCAL_COLLECTOR_GUIDE.md](V3_STAGE4_LOCAL_COLLECTOR_GUIDE.md). Previously shipped reviewer protocol: [V3_STAGE4_GOLD_INTAKE_RUNBOOK.md](V3_STAGE4_GOLD_INTAKE_RUNBOOK.md).
- Safety: source CLI never calls \`DesktopService.prepare()\`, \`ConfirmedExecutor\`, or an action policy authorization. Local human text, approved workspace entity identities and model traces stay in ignored \`artifacts/local/v3/gold/\`. **The Windows standalone GUI does not expose this workflow yet**; run from Python repository source.
- CI: [V3 Calibration Lab Windows/Linux](https://github.com/amirbeigi-dev/Whisper-Powered-Voice-to-Action-Desktop-Assistant/actions/runs/44609591022) **73 passing tests on each OS** for the final reviewer wizard plus earlier collector/hashing/proxy-gate integration. These are simulated input/model/reviewer unit tests, **not** actual user-human labels or real Qwen/CUDA runs.
- **Gate remains Stage-4 R3 PENDING HUMAN DATA:** no real original-goal corpus, producer response envelopes or independently reviewed y_sem/y_task counts in GitHub; no task-head training, calibration, promotion or release. Stage 1–3 frozen synthetic baseline results unchanged.


## Stage 4 FULL-CORPUS execution update (user explicitly rejected pilot) — 2026-11-19
- **User preference:** no two-, eight-, twenty- or 500-case pilot; proceed with one complete independently authored dataset and all model observations/reviews. The previous [V3_STAGE4_LOCAL_COLLECTOR_GUIDE.md](V3_STAGE4_LOCAL_COLLECTOR_GUIDE.md) is now marked historical. **Current runbook:** [V3_STAGE4_FULL_EXECUTION_GUIDE.md](V3_STAGE4_FULL_EXECUTION_GUIDE.md).
- New **\`scripts/v3_stage4_full.py\`**: export current user-approved entity IDs, create empty human-editable CSV with no synthetic rows, validate all source CSV records/8 intents/arguments/approved canonical entity IDs, co-group exact matching reference text/family/speaker/session/template/workspace IDs, assign one deterministic split per global local corpus group (or reject conflicts), and freeze all rows, hashed, BEFORE any inference. No fixed row cap, no invented task labels.
- \`full\` runs \`scripts.v3_stage4_collect.infer\` for **every frozen row** with both selected actual local Qwen LoRA and T36-B through read-only DesktopDryRun. \`infer-full\` can retry an unsuccessful run from unchanged frozen goals after fixing model loading; mid-run per-request checkpointing is **not yet implemented**, so a crash during long inference means rerunning inference.
- Full independent sem/task review remains a true manual two-reviewer + third adjudicator path, using \`scripts/v3_stage4_review.py\`. New \`scripts/v3_stage4_support.py\` reports per-backend verified-*format* reviewer class counts and frozen Split roles with the existing \`src/verifier/task_support.py\` numeric gate. It never declares provenance certified or deployment calibration approved.
- Full-corpus unit tests \`tests/calibration_lab/test_v3_stage4_full.py\` test **1,001** submitted test-only rows (beyond pilot 500 cap), grouped source/text/speaker leakage, all eight intents, write-once freeze, approved targets, unresolved labels and cross-producer support. **CI [44613454708](https://github.com/amirbeigi-dev/Whisper-Powered-Voice-to-Action-Desktop-Assistant/actions/runs/44613454708): 81 passed on Windows and 81 on Ubuntu**; fixture models only, no local real model inference in CI.
- Stage-4 **true human-data gate still OPEN**: zero real independent user-corpus rows, real local Qwen/T36 output from full corpus, or adjudicated label support received yet. The operator must supply one complete real human-authored CSV, then execute full on their own machine. Existing 18/256/800 synthetic baselines are NOT human task gold, and never silently substituted.


## Synthetic-only automatic evaluation path when no human original-goal corpus exists — 2026-11-20

**Operator clarification:** They have no already human-authored instruction corpus, and the previously generated \`human_goals.csv\` is empty. Do **not** ask the user to hand-write hundreds/thousands of purported independent human goals, and **do not** auto-fill that CSV with generated text while retaining \`human_desktop_text\` provenance. The blank \`human_goals.csv\` can remain unused.

**New non-human-data workflow:** \`scripts/v3_synthetic_auto.py\` uses the existing SHA-locked Synthetic Desktop V2 \`original_goals.jsonl\` (1,520 generated scenarios, 2 reference variants each), \`semantic_pairs.jsonl\` (6,080 deterministic candidate contrast labels), \`dialogue_cases.jsonl\` (360 scripted examples) and their source manifest. It creates a synthetic-only Registry (never approved Windows paths), pins the selected actual local Qwen adapter/base and T36-B model release weights, then performs exactly **3,040 synthetic text NLU+Resolver dry-run attempts per backend** (6,080 paired input attempts total if both enabled) **without an executor, audio or OS mutation**. The preexisting 6,080 semantic contrast pairs are a separate dataset, not a second set of 6,080 model outputs. \`RUN_LOCK.json\`, append-only \`observations.jsonl\`, \`FINAL_REPORT.json\`, and source/model-hash checked \`--resume\` support one complete batch on the user's own PC. No user CSV required. Windows Git CRLF checkout is accepted only when canonical LF bytes match the frozen source SHA-256.

**Scientific status:** This is a complementary, clearly labeled **SYNTHETIC NLU ROBUSTNESS EVALUATION** (all intents, two differently trained backends), *not* independently human-authored \`y_task\` gold, calibrated real task-confidence, or real Whisper ASR. No Stage 4/R3 human-gold gate or Stage 5 training/calibration gate is closed by the synthetic evaluation, regardless of accuracy. \`y_task\`, \`q_task\` and \`q_sem\` remain null and \`calibration_eligible=false\`. See [V3_SYNTHETIC_AUTO_FULL_GUIDE.md](V3_SYNTHETIC_AUTO_FULL_GUIDE.md).

**Reason for separate path:** Synthetic V2 slot/entity names are fictional, not the user's 23 real approved app/file/folder names; the fictional registry makes model/proposal testing reproducible without granting real Windows privileges. True independent Desktop task support still requires a separate study with genuinely human-established original goals, frozen actual upstream mistakes, independent review and family-disjoint evaluation.


## 2026-11-20 — Verifier dual-head implementation, no pilot/manual CSV and no Qwen-run dependency

**User priority reiterated:** Stop re-running already accepted NLU benchmarks or demanding small smoke tests. The in-progress separate whole-corpus local Qwen/T36 synthetic comparison may take hours and MUST remain intact. Immediately advance **Q_sem/Q_task actual training pipeline** independently, rather than blocking on that run or asking for thousands of human labels.

**Next major work is implemented in CODE** on \`v3\`, with guide [V3_DUALHEAD_SYNTHETIC_EXECUTION.md](V3_DUALHEAD_SYNTHETIC_EXECUTION.md):
- \`scripts/v3_verifier_synthetic_data.py\`: SHA-locked 6,080 programmatic candidate pairs -> full dual-head \`y_sem\` labels and **strictly synthetic task proxy** \`y_task\` labels from frozen generated goals + fictional resolved entities; missing task/search-result evidence produces null, not 0. No reference goal/target label is passed to the model. Existing six family-distinct source partitions retained, train only on \`verifier_fit\`, model-select only on \`model_select\`, temperature/policy/final separate.
- \`scripts/v3_verifier_synthetic_train.py\`: initialize from local existing Verifier DistilBERT \`model.safetensors\`, train BOTH \`semantic_head\` and \`task_head\` using masked BCE and 12 feature values + 12 missing masks, optional full encoder tuning. Freeze encoder by default; leave original NLU/Verifier releases untouched. Save full trained safetensors, lineage and epoch/held-out metrics; \`FINAL_REPORT.json\` only if completed.
- \`scripts/v3_verifier_synthetic_calibrate.py\`: posttraining synthetic-only independent temperature/policy/heldout report, stable NLL/Brier/ECE/risk-coverage. **Does not** emit deployed calibration, change live threshold, grant a task-head-valid status or authorize any action.
- CI (lightweight, no real weights): 97 passing tests each Windows/Linux for full dataset/labels and calibration provenance, plus prior tests. CI validates code and fixtures only.

**Honest scope:** This is the actual **synthetic research training implementation** and deliberately does not assert the user's GPU has already run the new training or that a synthetic-proxy task score is production-calibrated. The in-progress \`v3_synthetic_auto\` observations lack full predicted slots/proposal and resolver evidence, so they are not silently relabeled as equivalent to genuine frozen model proposals. They remain useful real-model *synthetic benchmark* results. Training of this new Verifier checkpoint on the user's GPU, plus integration/re-scoring/real Windows controls, remain future operator actions. Stage 4 independently human-original task gold remains open. This is not grounds to delay synthetic training work or require manual annotation.


## 2026-11-20 — Post-6080 confirmed operator roadmap

**Current detailed stage-by-stage execution source:** [V3_EXECUTION_ROADMAP_AFTER_6080_20261120.md](V3_EXECUTION_ROADMAP_AFTER_6080_20261120.md). This consolidates the ORIGINAL 10 V3 stages and the newer full Colab-trained Verifier, real Windows spoken OPEN_APP success, full completed and backed-up paired 6,080 synthetic NLU inference, preserved task-data scientific limitations, and outstanding policy/clarification/Qt/SQLite/benchmark/release items.

The user's uploaded \`FINAL_REPORT.json\` independently confirms \`all_requested_cases_completed=true\`, 6,080 attempted local synthetic-text requests and zero Windows mutations. Qwen: 3,036/3,040 intent exact and 2,859/3,040 synthetic proposal matches; T36: 2,849/3,040 intent exact, 2,753/3,040 proposal matches and 191 unavailable proposals. The user reports a separate backup. **Do not repeat the completed 6,080-case inference.** \`observations.jsonl\` is a private local archive; it currently lacks full model proposals and Verifier feature evidence. The next engineering stage is S1 **full Verifier evaluation and target/source-bound evidence capture**, followed by S2 disposable Windows tasks, S3 supported \`Q_task\` calibration/validation, S4 policy + post-clarification re-scoring, S5 Windows app/SQLite/PySide6 and all-eight-intent acceptance, S6 research/ablations/release. Neither \`task_head_validated\` nor early \`hard_checks_required\` policy route should be manually overwritten.
