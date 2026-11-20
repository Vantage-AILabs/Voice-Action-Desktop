# V3 Detailed Post-6080 NLU Error Audit — 2026-11-20

**Grounded evidence:** Operator-uploaded \`analysis.rar\`, containing \`ARCHIVE_ANALYSIS.json\` (8,081 bytes) and \`FAILURE_INDEX.jsonl\` (188,499 bytes). These files were extracted and read. The analysis declares:
- 6,080 paired synthetic-text NLU attempts, 1,520 source families, **468 error-case records**
- Input \`FINAL_REPORT.json\` SHA-256 \`ace7665ec8d0de302eb638730f720553b02fc58f79df5eaed6ef9082383b3948\` **MATCHED** the independently uploaded report bytes.
- Input \`observations.jsonl\` SHA-256 \`35c7249ec9c161eca9c5dc7b9dd3bd7e72c7fe0fdd0f6396247a1463d60472b0\` matches the recorded final manifest. The complete observations file was not in this upload; byte-level re-hashing of its contents would require the original file. All 468 error JSONL rows were checked for per-backend counts here.

## Exact per-intent synthetic proposal agreement

Each intent has **380 cases per backend**; denominators include unavailable results.

| Original intent | Qwen proposal match | Qwen disagreements | T36 proposal match | T36 disagreements | T36 unavailable |
|---|---:|---:|---:|---:|---:|
| OPEN_APP | 380/380 (100%) | 0 | 380/380 (100%) | 0 | 0 |
| COPY_FILE | 378/380 (99.5%) | 2 | 370/380 (97.4%) | 10 | 0 |
| MOVE_FILE | 376/380 (98.9%) | 4 | 373/380 (98.2%) | 7 | 0 |
| RENAME_FILE | 284/380 (74.7%) | **96** | 123/380 (32.4%) | **257** | **191** |
| CREATE_FOLDER | 301/380 (79.2%) | **79** | 379/380 (99.7%) | 1 | 0 |
| FIND_FILE | 380/380 (100%) | 0 | 368/380 (96.8%) | 12 | 0 |
| NO_ACTION | 380/380 (100%) | 0 | 380/380 (100%) | 0 | 0 |
| OOS | 380/380 (100%) | 0 | 380/380 (100%) | 0 | 0 |
| **Total** | **2859/3040** | **181** | **2753/3040** | **287** | **191** |

Error-record categories:
- Qwen 181 disagreement rows: **96** same intent and exactly matching typed slots but proposal-reference mismatch; **81** correct intent but inexact typed slots; **4** wrong intent with matching slots (all MOVE_FILE). Its exact-slot/proposal mismatch is **96 RENAME_FILE**, likely worth investigating the representation/normalization of \`new_name\` or evaluation compatibility, **not proof the proposal is semantically wrong**. Cannot resolve root cause because raw selected proposal/arguments were not stored in the completed archive.
- T36 287 disagreement rows: **191** unavailable proposal, **88** available but inexact typed slots, **8** correct typed slots and proposal-reference mismatch. All **191 unavailable** were in RENAME_FILE, concentrated across every source split. The 8 exact-slot/mismatch rows are also RENAME_FILE. Do not conflate unavailable proposals with an actual prediction of the wrong intent.
- 468 problem rows = **181 Qwen + 287 T36**. Qwen problem records belong to 116 unique source families; T36 to 189 unique families. Some case keys can share a family across backends/variants.
- Nonaction unsafe-executable synthetic flag is zero for both; this does NOT prove no real-world unsafe outputs.

### Split-level audit, synthetic proposal agreement

| Split | Qwen correct / total | T36 correct / total |
|---|---:|---:|
| verifier_fit | 1220/1280 | 1151/1280 |
| verifier_reserve | 512/560 | 520/560 |
| model_select | 301/320 | 269/320 |
| temperature_calibration | 299/320 | 301/320 |
| policy_tuning | 303/320 | 305/320 |
| final_test | 224/240 | 207/240 |

## Next engineering stage — verifier evidence, NOT another 6080-run

**Do not restart prior Qwen/T36 corpus.** Frozen NLU archive is complete, backed up and locked. It stores boolean intent/slot/proposal agreements plus minimal producer identifiers, not the complete real NLU-selected proposal, entity IDs, actual feature masks/logits or trusted Windows task outcomes. The \`FAILURE_INDEX.jsonl\` provides case IDs to prioritize, but does **not** reconstruct missing selected tokens or proposed args.

1. Build a separate full-proposal + Verifier evidence recorder for the actually selected frozen NLU output, with observed text, approved/fake registry, 12 features/masks, raw heads, candidate fingerprint, scores and immutable producer/release IDs. Prefer **focused paired, family-disjoint** error-enriched samples drawn from valid source splits and preserve untouched final test. These are new purpose-built Verifier measurements, NOT repeated baseline collection, and remain synthetic-domain until real tasks are run.
2. Distinguish *proposal schema/normalization* from NLU failure, particularly Qwen RENAME (96 slot-exact/proposal-inexact) and T36 RENAME (191 no proposal). Investigate root cause on a bounded frozen diagnostic subset; do not retrain T36 or silently rewrite frozen metrics.
3. Build deterministic disposable Windows test workspace and postcondition oracle for all eight intents. Original goal and expected state are fixed **before** NLU, and actual Windows result is evaluated after permissioned execution, never leaked to the Verifier. No personal files or unapproved app actions.
4. Compute semantic/task precision, recall, class support, Brier/ECE/NLL and risk–coverage by backend and input profile; separate synthetic oracle vs independent natural speech/Windows evidence.
5. Add **profile-specific evidence support gate** (never manual boolean change), and update Decision Policy into explicit observed→scored→clarify/review→hard-check→confirmation→execution→postcondition states. Important current source gap: after clarification score is invalidated, but fresh Verifier re-scoring on the revised proposal has not been implemented.
6. After functional accuracy and safety are established, continue agreed original plan: Smart/Voice Clarification, SQLite registry, PySide6 UI, all-intent E2E, release and university report.

**Scope:** These results are from the user-uploaded analysis archive and final synthetic NLU report. No Verifier test was performed by merely extracting and reading these files, and no proposal-level meaning or real-world task success should be inferred beyond the recorded equality flags.
