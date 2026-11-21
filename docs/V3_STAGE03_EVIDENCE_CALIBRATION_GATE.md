# V3 Stage 03 — Independent-domain evidence and calibration gate (Phase A)

**Scope:** start Stage 03 without retraining R2 or FIND_FILE, without merging failed R3 branches, and without changing the Windows production policy. This is a read-only evidence contract/audit for the research and reliability workflow, not completed calibration.

## Why this is the real Stage 03

The prior Stage-02 suite captured 40 generated command cases for each of 8 intents per backend (Qwen and DistilBERT T36); 640 read-only records. A later operator-confirmed pilot was verbally reported successful for Qwen. Those facts verify functionality for a subset of the generated cases, **not** representative human-command `Q_sem` calibration or population-level Windows `Q_task` risk. Stage 02 reports legitimately leave `task_head_validated=false`.

Stage 03 is a **separate, evidence-aware calibration / domain support gate**. Original user goals, human review, action execution, and independently checked OS postconditions must remain distinct. Temperature fitting, policy selection, and the final test must use **family-disjoint datasets**. Don't fit or choose a threshold on the final test. Do not treat observationally confirmed cases as a randomized sample: user-selected confirmation causes selection bias. A few positive Windows runs do not estimate false-accept risk.

## Phase A delivered

- `scripts/v3_stage03_evidence_gate.py` — Python standard-library **read-only audit** of the existing Stage-02 run, with optional future independent human evidence. It doesn't execute actions, load/retrain model weights, or overwrite an existing Stage-03 run.
- `tests/calibration_lab/test_v3_stage03_evidence_gate.py` — checks locked scenario SHA, duplicate records, conditional Windows outcomes, family leakage, provenance, and lack of artificial FIND_FILE `Q_task`. The isolated local development test suite passed 7/7 (not a Windows end-to-end test).
- Writes one `STAGE03_EVIDENCE_AUDIT.json` under a new, ignored `artifacts/local/v3/stage03/` directory, **without copying transcripts or raw absolute Windows paths**.

The tool reports **counts**, not deployment accuracy. It never authorizes calibration or deployment by itself, and preserves `task_head_validated=false`.

## Operator commands (PowerShell 5.1, from repo root)

After switching to the Stage-03 feature branch, or after later merging this Phase A tool into your chosen working branch:

```powershell
$python = "$env:LOCALAPPDATA\VoiceActionAssistant\runtime\Scripts\python.exe"
& $python -m scripts.v3_stage03_evidence_gate `
  --stage02-out artifacts/local/v3/stage02/windows-pilot `
  --out artifacts/local/v3/stage03/pilot-audit-01
```

Use a **new** output directory for each run. The script refuses to overwrite existing outputs. The pilot's `OBSERVATIONS_qwen_confirmed.jsonl` should reflect any completed confirmations; if the previous session did not finish, the audit will report only the rows actually present. The original full `windows-r1` benchmark can be audited separately, but it contains read-only cases and doesn't replace the pilot.

No additional 640 manual confirmations are required to run this *audit*.

## Future independent human-domain evidence

Optionally supply `--human-evidence artifacts/local/v3/stage03/human-evidence-v1` containing **separate**, family-disjoint files:

- `temperature_calibration.jsonl`
- `policy_tuning.jsonl`
- `final_test.jsonl`

Each newline is one actual, independently human-authored/reviewed user-goal event, with a Stage-03 evidence record. Minimal schema (example only, **do not fabricate human evidence**):

```json
{
  "schema": "v3-stage03-human-evidence-1",
  "case_id": "independent-unique-case-id",
  "family_id": "independent-speaker-and-command-family-id",
  "original_goal_provenance": "human_written",
  "original_goal_human_reviewed": true,
  "domain": "real_user_text",
  "backend": "qwen",
  "intent": "COPY_FILE",
  "q_sem": 0.8,
  "y_sem": true,
  "q_task": 0.7,
  "y_task": null,
  "windows_postcondition_verified": false
}
```

**The example is a schema illustration and is not training/evaluation evidence.** Set `y_task` to a Boolean only after an independent Windows postcondition is actually checked (`windows_postcondition_verified=true`). Rejected, blocked, expired or skipped actions have `y_task=null`. For FIND_FILE/NO_ACTION/OOS, both R2 neural `q_task` and `y_task` stay `null`; guard/search evidence must be evaluated separately. Do not claim `y_sem=true` because the proposal matched a synthetic reference; it requires independent human-goal annotation.

Phase A checks provenance and disjoint families, then reports counts in each split. It does not auto-fit temperatures, auto-enable policies, or declare a deployment gate passed even when records are structurally valid. A separate Phase B must implement exact temperature fitting on the calibration split and confidence/risk/coverage selection only after domain adequacy and negative labels are reviewed. The final test must remain untouched until the protocol is locked.

## S3 next gates, not yet complete

1. Audit actual Stage-02 confirmed pilot receipts and ensure known task postconditions and any safety anomalies are counted correctly.
2. Capture genuinely independent human-command families with both positive and negative semantically labeled proposals; include diversity in spoken noise, entity aliases, negation and ambiguity. Reserve family-disjoint splits from the outset.
3. For R2's five executable intents, independently verify eligible Windows task outcomes; preserve unknown/missing outcomes separately. Include actual task failures rather than only confirmed success cases.
4. **Only then** fit temperature on `temperature_calibration`, select acceptance/clarification thresholds on `policy_tuning`, and evaluate risk/coverage on `final_test`. Publication of model metrics must disclose coverage, denominators, selection bias, per-intent calibration and source-domain limitations.
5. The R2 original weights and Windows production decision policy stay unchanged until a separate safe deployment review.

## Unchanged decisions

- R2 remains the selected five-intent research model; no new full-model retraining here.
- FIND_FILE neural extension R3/R3.1/R3.2 was not accepted; revisit later in a separate experiment, not Stage 03.
- FIND_FILE, NO_ACTION and OOS must not have fabricated R2 task-head scores.
- The previous R3 draft PR must not be merged merely to proceed through Stage 03.
