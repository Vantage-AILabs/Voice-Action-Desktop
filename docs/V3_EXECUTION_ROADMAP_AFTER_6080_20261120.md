# V3 — Next Execution Roadmap After Full 6,080 Local NLU Run
Date: 2026-11-20 | Branch: \`v3\` | Status: staged execution plan, not a claim that pending work has run

## Operator decisions carried forward

- **No repeated smoke/pilot loops, no rerun of the ~400-minute 6,080 inference, no retraining frozen Qwen or T36-B for its own sake.** Qwen3-4B+LoRA remains primary NLU; DistilBERT T36-B manually selectable. Keep existing V2/main untouched.
- The original \`human_goals.csv\` is empty; **no manually writing thousands of commands and no manual review of thousands of synthetic examples**. Build controlled-oracle, independent-family synthetic and disposable-Windows task benchmarks in bulk; AI annotations can be recorded as AI/automatic rather than fabricated human labels.
- **Keep ASR/Whisper, NLU+Resolver, two-head Verifier, Decision Policy, clarification, Windows-safe executor, GUI/package and final research/ablations in ONE roadmap.** Do not skip final application or evaluation.
- No synthetic score authorizes Windows execution. No false \`task_head_validated=true\` or policy promotion: use evidence-bound profile gates, independent test evidence and separately retained preflight/preview/confirmation.

## Closed milestones: DO NOT REPEAT

### C1. Frozen NLU synthetic baseline — COMPLETE

Operator-provided \`FINAL_REPORT.json\`: \`all_requested_cases_completed=true\`, \`observations=6080\`, \`completed_utc=2026-11-19T23:46:08.538373+00:00\`, observations SHA-256 \`35c7249ec9c161eca9c5dc7b9dd3bd7e72c7fe0fdd0f6396247a1463d60472b0\`. **Operator confirms backup taken.**

| Synthetic-text NLU/Resolver metric | Qwen 3040 cases | T36 3040 cases |
|---|---:|---:|
| intent exact | 3036 / 3040 (99.87%) | 2849 / 3040 (93.72%) |
| slots exact | 2959 / 3040 (97.34%) | 2761 / 3040 (90.82%) |
| proposal-reference match | 2859 / 3040 (94.05%) | 2753 / 3040 (90.56%) |
| unavailable model proposal | 0 | 191 |
| wrong executable on programmatic NO_ACTION/OOS | 0 | 0 |

This is **actual local frozen-model NLU inference on generated synthetic text**, not a verifier evaluation, real ASR, independent original-goal task success, or OS file-action postcondition experiment. Preserve \`RUN_LOCK.json\`, \`observations.jsonl\`, \`FINAL_REPORT.json\` privately. They are under \`artifacts/local/v3/synthetic/full-v2-001/\`, ignored by Git.

**Observation schema limitation:** \`observations.jsonl\` stores case key, expected/predicted intent, exactness flags, statuses and backend attempts, **not complete selected predicted slots, full proposal arguments or all 12 verifier input features**. It cannot be relabeled as a frozen full-proposal human Task-gold dataset or scored by the trained neural Verifier merely by changing JSON metadata.

### C2. Full dual-head Q_sem + synthetic-proxy Q_task training — COMPLETE ON COLAB

Five optimizer epochs completed; best epoch 2. Encoder, semantic head, task head all changed, checkpoint reload logits identical. Full checkpoint model SHA \`f8a641248eeb68946bccbb041a1840801edc0785def40e360120a4623b7d4a33\`. Research-only synthetic heldout: Q_sem Brier \`0.030715\`, Q_task Brier \`0.008976\`; Q_task false accepts \`6/156\` above chosen synthetic threshold. Full model is available in private Drive; code handles single full checkpoint without old V3.1 task overlay.

### C3. Windows one-case full model integration — VERIFIED FOR OPEN_APP ONLY

User's 5-second Whisper \`open notepad\` speech -> T36 OPEN_APP/APP notepad -> unique approved entity -> full model \`q_sem=0.94801109\`, \`q_task=0.92666555\`, task_head_validated false, user confirmation + Windows visible AUMID postcondition true. This is proof BOTH HEADS executed in Windows, **not evidence of general task-head performance**. Research policy \`hard_checks_required\` in early dry-run is not identical to the separate confirmed executor outcome. Seven numeric feature masks missing for this profile (some structurally not applicable). Do not call this an 8-intent E2E pass.

## Main execution stages (ordered by remaining dependency, not dozens of pilots)

### S1. FULL Verifier evaluation harness + case selection from preserved evidence — NEXT

**Input:** read-only original 6,080 NLU observation archive and its verified manifest; 6,080 existing separate synthetic semantic contrast pairs; pinned full dual-head release; original frozen grouped splits. **No repeat of existing 6,080 model calls.**

**Build:** a deterministic report/audit of NLU errors by original intent, family, split and producer (including all 191 T36 unavailable cases) using the local archive; select family-distinct known positives/negatives, correct and failure cases as candidates for fresh full-proposal/evidence capture ONLY where the old archive is insufficient. Build one complete **Verifier-specific** corpus evaluation pipeline that records current complete proposal, slots, resolved IDs, text, 12 numeric values + missing flags, raw logits, scores, pinned source/model IDs. For sem/task comparisons use the exact correct definition; do not count manually perturbed candidates as actual frozen Qwen/T36 proposals.

**Measure:** both-head accuracy/precision/recall/F1, class support, conditional false-accept rate, Brier/ECE/NLL, missingness and source/backend strata, including FIND_FILE/NO_ACTION/OOS support vs abstention. Distinguish synthetic oracle, real collected instruction, audio and actual postconditions as source domains. **No claim real Q_task validated from synthetic alone**.

**Exit:** full, immutable Verifier evaluation report and error breakdown, with reproducible inputs and no label leakage. Explicit coverage/abstention for unsupported intents; no silent threshold or runtime promotion.

### S2. Real Windows task ground-truth runner + trustworthy labels

**Build:** isolated, disposable Windows workspace/inventory; safe scenario generator for 8 intents with known original intent/role/approved target and expected state BEFORE NLU output. Read-only prediction/Verifier observation comes before any action. Deterministic task-oracle checks original goal/proposal compatibility; separately test post-execution effects when user explicitly authorizes controlled actions (file hashes, source/destination state, app AUMID, FIND_FILE ranking/results, non-actions). Cover wrong file, wrong target, renamed/missing source, duplicate alias, stale workspace, negation and ASR mismatch. Restore/recreate test fixtures after each case. Real user files/root never used.

**Labels:** automatic deterministic outcome if directly verifiable; unknown/null when intention or outcome cannot be determined; AI-assisted review optional but never represented as independent human judgement. Small representative genuine/natural recorded or user-confirmed command set helps measure transfer; **no requirement to manually label thousands of generated cases**. Keep speaker/ASR domain separate.

**Exit:** integrity-locked evidence profiles with real Windows postconditions, Q_sem/Q_task known/unknown support by class/backend/family, and clear automatic vs human provenance.

### S3. Calibration, accuracy and \`task_head_validated\` support gate

**Build:** train-fit/model-selection/temperature-fit/policy-selection/final-test disjoint by original request/family/template/speaker/workspace. Per-producer and per-evidence profile task support; never use final test to select thresholds. Compute class denominators, bootstrap uncertainty, Brier/ECE/NLL, risk–coverage, false acceptance, wrong entity, timeout/missing outputs and costs. Compare semantic-only, task-only, rules-only, numeric-only, fused full neural and calibrated controls. Require materially sufficient positive AND negative task outcomes and independent representative holdout under project's documented protocol (e.g. 100/100 task outcomes in reserve and combined temperature/policy, 30 families per outcome, and both labels in each calibration split), with any exceptions clearly documented.

**Runtime:** \`task_head_validated\` is **currently deliberately false in \`src/verifier/full_research_runtime.py\`**. Only a new SHA-bound profile support manifest/calibration may enable true on its supported evidence domain. For unsupported intents, backends or missing features output null/abstain and safe fallback. Do not edit the boolean by hand.

**Exit:** a frozen, domain-qualified evaluation and calibration release with justified thresholds. If support fails, keep research-only scores and improve evidence/sampling, not fabricate positives.

### S4. Decision Policy + post-clarification re-scoring (complete integration)

**Build:** explicit stage-wise states \`observed\`, \`unresolved\`, \`scored\`, \`clarify\`, \`review\`, \`blocked\`, \`confirmed\`, \`executed\`; don't call an initial \`hard_checks_required\` guard a failed OS task. Apply calibrated eligible head(s) to choose among **clarify, reject, proceed-to-preview**, not OS authorization; preserve deterministic stale workspace/source checks and exact confirmation.

**Critical existing gap:** \`src/desktop_app/service.py\` currently invalidates old scores after clarification, but does **not** run fresh verifier neural inference on the revised proposal. Bind new fingerprint, current registry and new resolved evidence; null old logits; re-score and confirm anew. Test short reply, option two, cancel, changed target, stale fingerprint and changed workspace.

**Exit:** coherent single user-visible route/diagnostics and no contradictory misleading early \`reject\` display; stale or unsupported scores never trusted.

### S5. Full eight-intent Windows product, voice clarification, SQLite and PySide6

**Build:** approved-app suggestion selection and bounded spoken \`option two/yes/no/cancel\`; versioned SQLite registry with migrations and aliases; upgrade Tk UI to PySide6; correct CPU/GPU and saved model selection; packaging/installer, safe update path and fully visible authorization UX. Windows eight-intent end-to-end with independent pre/post checks and malformed, ASR-error, missing/ambiguous and out-of-scope cases. Preserve existing working frozen NLU/Whisper models, Windows confirmation and hard checks.

**Exit:** user-installable Windows program with verified all-eight-intent behavior and safe rollback.

### S6. Final research, public benchmarks, ablations and release evidence

**Build:** report Whisper ASR WER/CER and speech stability on real audio; SLURP/EdAcc only on their valid native profiles (no invented desktop labels), matched Qwen/T36/Verifier comparisons, separate true/synthetic risk–coverage, 3 seeds or documented limitations, confidence intervals, CPU/GPU latency/resource measurements, threat/safety cases, diagrams G1–G4, reproducible study and signed release manifests.

**Exit:** reproducible academic report, demo and production release distinct from research-only confidence.

## Stage tracker

| Gate | Current status | Next work |
|---|---|---|
| NLU full 6080 / backup | **COMPLETE, archived** | no repeats |
| full Q_sem + Q_task train/reload | **COMPLETE, synthetic only** | keep model frozen for evaluation |
| Windows one-case verified use | **COMPLETE OPEN_APP** | general multi-intent evidence not yet claimed |
| S1 full Verifier benchmark | **NEXT, NOT YET RUN** | build/import from frozen evidence + capture missing full proposals |
| S2 Windows controlled task labels | **PENDING** | build isolated runner |
| S3 task confidence validation | **PENDING** | per-profile supported calibration |
| S4 policy + fresh clarification score | **PENDING** | implement safe state transition |
| S5 Windows all-intents / GUI / SQLite | **PENDING** | user acceptance and packaging |
| S6 final research and report | **PENDING** | cross-source evidence and ablations |

## Immediate operator request for S1

If sharing to ChatGPT, supply \`artifacts/local/v3/synthetic/full-v2-001/observations.jsonl\` **from the already finished backup** (not a rerun). Its \`sha256\` must equal \`35c7249ec9c161eca9c5dc7b9dd3bd7e72c7fe0fdd0f6396247a1463d60472b0\`. Do not upload local user workspace paths or raw private audio. The already received \`FINAL_REPORT.json\` closes the aggregate accounting step; the observations enable per-intent/per-family and failure-case analysis. Full score and task-validation inputs must still be recorded separately.

## Source-of-truth alignment

This staging consolidates \`docs/V3_MASTER_PLAN.md\` stages 1–10, \`docs/V3_VERIFIER_EVIDENCE_PROTOCOL.md\`, completed Colab release at \`docs/V3_FULL_COLAB_CHECKPOINT_TO_WINDOWS.md\` and the user's newest actual complete 6080-report plus 5-sec \`open notepad\` Windows trace. The user-supplied ChatGPT short-share URL was not accessible through this session, so no claim is made to have examined its unseen contents; all explicit earlier milestones already present in V3 repository and ongoing conversation are preserved above. Update \`docs/V3_WORKLOG.md\` when S1 outputs genuinely exist.


## Stage 01 implementation checkpoint — 2026-11-20

**CODE + WINDOWS/LINUX FIXTURE TESTED, NOT YET RUN WITH USER'S SAVED LOCAL FULL MODELS.** Reproducible operator commands and exact evidence/abstention policy are in [V3_STAGE01_FULL_VERIFIER_BENCHMARK.md](V3_STAGE01_FULL_VERIFIER_BENCHMARK.md). The new paired \`scripts/v3_verifier_benchmark.py\` selects at most 80 original families, runs both frozen NLU backends on the same selected texts and the already-trained full Verifier, and writes actual complete proposals/feature masks/logits/results. It does not repeat the 6,080 cases, execute Windows actions, train anything, use real audio, or set \`task_head_validated=true\`. Model release checksums are compared to the original archive. The synthetic/intent/error-enriched selection is diagnostic, NOT independent user-task or real-world accuracy. Stage 01 stays OPEN until the user's actual local selected run output is inspected; Stage 02 remains next.
