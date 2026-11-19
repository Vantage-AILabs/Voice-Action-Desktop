# Voice Assistant V2 — Product First, Research Second, Final GUI Last

**Created:** 2026-11-18 (Europe/Istanbul)  
**V2 branch:** `feature/voice-assistant-v2-product-research`  
**Frozen V1 source:** `feature/windows-voice-assistant-app` at `09f973aef45b8c1d76bfa6dc90a144828b311549`  
**Purpose:** implement and validate improvements without modifying V1, integration branches, `main`, or original teammates' experimental records.

## Single source of truth for progress

- Change `[ ]` to `[x]` **only after evidence exists**, and record the commit/run/evidence link next to the completed acceptance gate.
- Each future project update must report `G0–G7 completed: N/8`, `Current`, `Next`, and `Blockers`.
- "Implemented", "unit-tested", "Windows-tested", "trained", and "independently evaluated" are distinct claims.
- Existing checkpoints, data splits, manifests and experiment archives remain immutable. Changes to training require a new run ID, config and data manifest.
- All new application source commits target this branch; no merges to original branches or `main` without explicit separate instruction.

## Goals and acceptance gates (the intended sequence)

### G0 — Isolate and anchor V2 (complete)
- [x] Create `feature/voice-assistant-v2-product-research` at the exact checked V1 source commit above.
- [x] Commit a permanent, version-controlled V2 roadmap and acceptance checklist.
- **Evidence:** V2 branch and this tracked roadmap; no V1 changes.

### G1 — Inspectable daily runtime + independently selectable NLU
- [x] Add a session-only per-request trace of ASR producer/text, NLU backend, slots/offsets, resolver, verifier, policy and execution; no disk persistence or raw exception messages (local UI still displays user-recognized text and approved paths).
- [x] Provide `qwen_only`, `distilbert_only`, `primary_fallback`, and `compare_no_execute` modes without conflating incomparable probabilities.
- [x] Surface load/fallback reason, latency, and errors for each backend.
- [x] Unit tests for each mode; compare mode must not trigger OS actions.
- **Gate:** independent Qwen/T36 paths are reproducibly testable; errors cannot be silently masked.

**G1 evidence:** Commit `f98ab110db4842dc6db0401a4c8c3523fd8e89a6` (feature implementation from earlier commits); Windows CI [44368768030](https://github.com/amirbeigi-dev/Whisper-Powered-Voice-to-Action-Desktop-Assistant/actions/runs/44368768030) succeeded; 92 passed, 2 GUI tests skipped due to missing Tcl/Tk on hosted runner. No real GPU inference or manual GUI acceptance is claimed.

### G2 — Robust argument grounding + complete clarification
- [x] Per-intent required fields and resolution states: `APP`, `SOURCE`, `DESTINATION`, `NEW_NAME`, `QUERY`; retain exact observed text and provenance.
- [x] Integrate `DialogueManager` into `DesktopService`, not only standalone fixtures.
- [x] Missing/ambiguous approved file or app -> targeted question or bounded candidates -> response -> full re-resolution and validation.
- [x] Enforce request/workspace binding, timeout, two-turn limit and cancellation; no "best guess" mutation target.
- **Gate:** incomplete commands can be completed safely without starting a fresh unrelated request.

**G2 evidence:** New `src/desktop_app/clarification.py` and bound `DesktopService.answer_clarification`; targeted questions, numbered candidate choices, exact alias answer resolution, 60-second expiry, two invalid-attempt cap, at most two distinct missing fields, explicit cancellation, fresh re-inference/workspace check and independent ConfirmedExecutor preflight. Manual answers never inherit old verifier scores and never auto-execute. **The 60-second G2 original timeout was raised to 180 seconds per question during G4 acceptance (CI 44390018332).** Windows CI [44371411931](https://github.com/amirbeigi-dev/Whisper-Powered-Voice-to-Action-Desktop-Assistant/actions/runs/44371411931) succeeded with 102 passed / 1 GUI test skipped; model weights and manual live microphone/GUI trials remain pending in G4/G7.

### G3 — Verifier integration, real evidence and safe decision contracts
- [x] Expose `q_sem`, `q_task`, `task_head_validated`, missing feature flags/names, feature schema, calibration lineage, and explicit reasons when values are null.
- [x] Separate neural research scores from deterministic Windows authority; inspect real local workspace through read-only **non-authorizing** snapshots, with trusted native OS rechecks remaining inside ConfirmedExecutor.
- [x] No synthetic-only task score, a positive read-only snapshot, or arbitrary threshold can authorize OS execution.
- [x] Keep policy promotion **disabled**: V3.2's existing 0/144 synthetic audit does not validate a live auto-accept policy. Require independent upstream-prediction evaluation under G5/G6 **before any future reduction of confirmations**. All actionable commands still require an exact preview and typed confirmation; `NO_ACTION`/`OOS` never execute.
- **Gate:** verifier works observably and fails closed, and every accept/review/clarify/reject reason is testable.

**G3 evidence:** Added `src/desktop_app/verifier_evidence.py` (read-only actual local approved-root checks) and `verifier_diagnostics.py` (explicit synthetic calibration lineage, missing features, explainable null scores); response/GUI show both, and `DesktopService` blocks invalid snapshots before any review. Clarified proposals receive fresh checks and never inherit an earlier neural score. Windows CI [44374517950](https://github.com/amirbeigi-dev/Whisper-Powered-Voice-to-Action-Desktop-Assistant/actions/runs/44374517950) succeeded: 113 passed, 1 Tk GUI skipped, Windows package built. [Detailed acceptance status](V2_VERIFIER_G3_STATUS.md). **No independent live-calibration study, real-GPU acceptance, automatic approval or training is claimed.**

### G4 — Functional product acceptance on Windows
- [x] **Context-aware entity suggestions (code/Windows CI):** use only approved, version-bound workspace file/folder names after ASR/NLU, without changing Whisper; rank top 1–5 near matches for unresolved SOURCE/DESTINATION, show names and paths as uncertain options, and require a user-selected candidate, fresh resolver/workspace checks, independent preflight and typed confirmation. Never fuzzy-auto-resolve mutation targets. Synthetic regression: spoken `loca` observed as `loka`, distinct source/destination candidates, wrong option, stale registry, missing mention and no-execute. **Real model/microphone trial remains open under G4.** Filename-stem candidate matching fixes the reported `loka` vs `loca.txt` (full lexical 0.675 vs 0.72 suggestion cutoff, stem similarity 0.75), including after disambiguating two approved `dist` folders. Each follow-up question now has its own 180-second deadline rather than 60 seconds. Evidence: [Windows CI 44390018332](https://github.com/amirbeigi-dev/Whisper-Powered-Voice-to-Action-Desktop-Assistant/actions/runs/44390018332) (129 passed, no skips; Windows ZIP built), [details](V2_G4_CONTEXTUAL_ENTITY_RESOLUTION.md).
- [ ] Tests for `OPEN_APP`, `FIND_FILE`, `CREATE_FOLDER`, `COPY_FILE`, `MOVE_FILE`, `RENAME_FILE`, `NO_ACTION`, `OOS`.
- [ ] Disposable approved workspace; missing/duplicate identities, no-clobber, stale proposals, cancellation, wrong confirmation, expired tokens, symlinks/junctions and path traversal.
- [ ] Windows CI plus actual user-machine trials with real models; store independent evidence for each (do not claim CI tests are real GPU tests).
- [ ] Validate full trace and measured local latency by stage; preserve V1 working model paths and approvals.
- **Gate:** a working, testable V2 core without reliance on a polished GUI.

### G5 — Research data audit and honest benchmark baseline
- [x] **New isolated calibration-lab tooling (research infrastructure, not G5 completion):** feature/verifier-calibration-lab provides a one-click, non-executing 18-case/eight-intent fixture replay; optional local Qwen/T36 text inference; per-intent JSON/CSV/Markdown logs; repeat-run and provenance gates; and an offline temperature calibration AUDIT that blocks unreviewed/synthetic score rows and split-family leakage. CI on Windows/Linux [run 44397765701](https://github.com/amirbeigi-dev/Whisper-Powered-Voice-to-Action-Desktop-Assistant/actions/runs/44397765701): 11 tests passed per OS, 90 fixture observations per OS and 36 one-click batch observations per OS, no real model weights or OS execution. [One-click instructions](V2_CALIBRATION_LAB.md). **G5 baseline/audit of real upstream predictions is still unfinished.**
- [x] **Expanded Calibration Lab test infrastructure (synthetic G5 milestone, NOT real-world validation):** deterministic 256-case balanced and 800-case stress suites (32/100 per intent), named failure categories, family-grouped split manifests, separate intended entity target checks, p50/p95 model latency, explicit wrong-action-candidate detection, error_cases.csv and per-intent/per-scenario/per-split reports. GUI now selects smoke/balanced/stress. Real local Qwen/T36 inference on those suites can automatically export split-bound synthetic proxy labels for Verifier error analysis, but these are NOT human-reviewed, live-calibrated, trained checkpoints or verified post-clarification scores. No new microphone recordings required to use this stage. See [GUI guide](CALIBRATION_LAB_GUI.md). The real audio/corpus provenance and independent evaluation are still open.
- [x] **12-point plan, item #1: correct Entity/Safe-Abstention benchmark reporting** (Calibration Lab ONLY): versioned v2 synthetic annotation `expected_disposition` independent of Resolver output, disjoint entity-correct and safe-abstention denominators, unsafe complete proposal detection, negative-intent suppression, distinct policy/dialogue conflict for missing CREATE_FOLDER destination, and error_cases.csv that excludes correctly abstained ambiguous references. Evidence: [CI Windows+Linux run 44421107699](https://github.com/amirbeigi-dev/Whisper-Powered-Voice-to-Action-Desktop-Assistant/actions/runs/44421107699); no real model inference on CI and no Windows mutation. The production clarification flow is intentionally unchanged; fixing its flagged conflict is a later product task. **G5 real labeled benchmark and G6 training/calibration gates remain open.**
- [ ] Inventory each existing ASR/NLU/Verifier training run with repo commit, data manifest/split hashes, producer fingerprint, config/seed, checkpoint SHA, and evaluation provenance.
- [ ] Confirm real vs synthetic, reference vs ASR observed text, independent holdout vs reused model-selection sets, and family leakage.
- [ ] Freeze common input sets, approved workspace snapshots and evaluation code for Qwen, T36, resolver, verifier, and the V1 baseline.
- [ ] Compare **versions/branches by a frozen commit and matching checkpoints on the same test**, not by training "on a branch".
- [ ] Record exact-match, WER, intent/slot/entity, wrong-action, risk-coverage, missing/reject, p50/p95 latency; include uncertainty/limitations.
- **Gate:** baseline metrics are auditable, matched, and explicitly separated from training/dev results.

**Calibration Lab GUI evidence (separate non-executing research app; does not finish G5/G7):** Windows x64 self-checked GUI EXE with saved-model import from the old Assistant, bounded known-directory release discovery, persistent independent config, one-click 8-intent fixture + optional real local text NLU batch, reports tab, and opt-in human-labeled verifier temperature audit. CI [44408412551](https://github.com/amirbeigi-dev/Whisper-Powered-Voice-to-Action-Desktop-Assistant/actions/runs/44408412551): 18/18 headless safety/UI helper tests passed on Windows and Linux; 90 fixture observations per OS, packaged Windows bundle smoke 18 observations without OS action; Windows EXE/ZIP published. **Interactive GUI on a real user's machine and real model-weight inference still require validation.** [GUI use guide](CALIBRATION_LAB_GUI.md).

**T36 NO_ACTION/OOS targeted re-training prep (12-item plan #2, model training NOT YET EXECUTED):** Added a Train T36 tab and isolated source recipe in `scripts/t36_targeted_retrain.py`, with exact SHA-pinned original T34 training 6k and historical 1k dev, template-family-split synthetic hard negatives, pretrained existing T36-B WordPiece Viterbi release start, 65/35 sampling, 400-update default CUDA training, regression guard and new candidate-only checkpoint. Checked source-data prepare-only offline against the actual Drive originals: 6419 mixed train (419 new), 100 hard dev and 104 hard holdout; status dataset_prepared. Windows/Linux CI [44531476879](https://github.com/amirbeigi-dev/Whisper-Powered-Voice-to-Action-Desktop-Assistant/actions/runs/44531476879) passes GUI/data safety and Windows ZIP packaging without private weights or GPU. **The weight optimization, trained new release and efficacy comparison are still pending a user's CUDA run.** Training source data are not added to public GitHub artifacts; user can extract private T36 data pack alongside the app. [Training guide](T36_TARGETED_RETRAIN.md).

### G6 — Targeted retraining, ablations and paper contribution
- [ ] Diagnose benchmark errors **before** committing GPU time or changing model choices.
- [ ] Controlled matched ASR ordinary-LoRA vs critical-span weighted; track noise and command-sensitive WER; retain negative results.
- [ ] Joint DistilBERT reference-only vs checked-ASR mixture; compare to Qwen-only, T36-only, and adaptive routing under matched splits.
- [ ] Build a task-verifier fit from frozen upstream predictions and trusted read-only workspace evidence; calibrate on separate splits; do not promote if support/risk gates fail.
- [ ] Ablate numeric features, workspace features, task head, and routing; report effect size and cost/latency.
- [ ] Draft paper claim based on verified evidence, without asserting unproven first-ever novelty.
- **Gate:** reproducible experiment tables, ablations and failure analysis adequate for a defensible paper draft.

### G7 — Final GUI matching product/report promises + release
- [ ] Design clean Assistant screen showing recognized text, Intent, editable/clarifiable fields, candidate selection, exact preview, verification reason and execution outcome; keep Advanced JSON trace optional.
- [ ] Reconcile promised UI functionality (including Model Lab path/device/overlay/calibration, approvals, microphone input, no-action and errors) with existing Tkinter implementation and document any intentional design differences.
- [ ] Preserve unambiguous confirmation for file mutations; never visually imply research confidence equals permission.
- [ ] Regression-test UI, native Windows installer, fresh install/reinstall, model cache reuse/manual fallback, accessibility/layout.
- [ ] Update screenshots, user guide, implementation report, and benchmark limitations based on actual results.
- **Gate:** installable, usable V2 and evidence-backed final documentation.

## Start-of-work rules

1. Work G1 -> G4 **product first**; do not start new training just to make an output look better.
2. After G4, freeze input/output behavior before G5/G6 benchmarks and training.
3. Save final GUI polish for G7; minimal diagnostic/clarification controls needed for functional tests may precede it.
4. Use branch-specific commits and focused tests with each change; review all failures before calling a gate complete.
5. V1 and `main` stay untouched unless the user explicitly requests a reviewed merge.

## Progress snapshot

| Goal | State | Verified evidence |
|---|---|---|
| G0 — V2 isolation/tracker | COMPLETE | V2 branch created from source SHA; this file committed |
| G1 — Trace + NLU modes | COMPLETE (unit/CI) | Windows CI [run 44368768030](https://github.com/amirbeigi-dev/Whisper-Powered-Voice-to-Action-Desktop-Assistant/actions/runs/44368768030), 92 passed / 2 skipped; GUI/Tk live smoke and full weights still pending under G4/G7 |
| G2 — Grounding + clarification | COMPLETE (unit/CI) | [Windows CI 44371411931](https://github.com/amirbeigi-dev/Whisper-Powered-Voice-to-Action-Desktop-Assistant/actions/runs/44371411931), 102 passed / 1 skipped, 2-field dialogue regression |
| G3 — Verifier + safe policy | COMPLETE (diagnostics + fail-closed CI) | [Windows CI 44374517950](https://github.com/amirbeigi-dev/Whisper-Powered-Voice-to-Action-Desktop-Assistant/actions/runs/44374517950), 113 passed / 1 GUI skipped; **live trained Q_task/auto-accept NOT validated**, deferred G6 |
| G4 — Windows end-to-end product tests | IN PROGRESS — filename-stem clarification and 180s timeout Windows-CI verified; real user-machine/GPU acceptance pending | [Windows CI 44390018332](https://github.com/amirbeigi-dev/Whisper-Powered-Voice-to-Action-Desktop-Assistant/actions/runs/44390018332): 129 passed, no skips, Windows ZIP produced. Duplicate `dist` and `loka -> loca.txt` source proposal/review tested; user's new microphone trial remains open |
| G5 — Dataset/run audit + baseline | IN PROGRESS — automated offline lab only; real labeled data and model benchmark pending | [Research-only CI 44397765701](https://github.com/amirbeigi-dev/Whisper-Powered-Voice-to-Action-Desktop-Assistant/actions/runs/44397765701) Windows/Linux success, 11 tests per OS; no task-head training or deployable calibration |
| G6 — Retraining + novelty experiments | NOT STARTED | — |
| G7 — Final GUI + packaging/report | NOT STARTED | — |

**Completed: 4/8.** G4 and G5 have open work; G6/G7 not complete. Calibration Lab GUI is built/CI tested, but production Verifier model retraining, live after-clarification re-scoring and final Assistant GUI are still outstanding. Calibration-lab smoke fixtures must not be cited as real-model accuracy or successful deployment calibration. V1 feature branch, integration branches, `main`, original models and Drive data are unchanged.
