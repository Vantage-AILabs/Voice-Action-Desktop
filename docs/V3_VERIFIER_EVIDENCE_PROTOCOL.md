# V3 Verifier Gold Data, Training and Calibration Protocol
Version: draft v0.1, 2026-11-19. STATUS: DESIGN ONLY; awaits user confirmation for experiments.
Source of requirements: submitted Project 13 report, section 3.3.1–3.3.6 and section 4.3–4.6. This text is a V3 implementation/validation plan, not a completed human study.

## The first question: is a volunteer recording speech mandatory?
**No.** Q_task is a supervised binary outcome about whether a proposal matches the user's **independent original goal**, not a generic automatic speech-recognition target and not a speech model. The trained verifier consumes recognized transcript, proposed action, available approved context and numeric/missingness features. Voice is useful for realistic ASR errors and deployment validation, but not a strict prerequisite to prepare task labels or train an initial text-based verifier.
Possible trusted sources:
A) public real speech with independent reference transcription + intent/entity labels (SLURP on its native profile; preserve speaker/split permissions and original labels);
B) independently human-authored Desktop instructions and goal/workspace references, run through frozen Qwen/T36, with reviewers blinded to predictions where possible;
C) voluntary **consented** Desktop speech recordings, where the speaker's intended goal is written/confirmed **before seeing model prediction** and annotators independently check intent, arguments and entity IDs. This is valuable for final real-ASR/domain evaluation, not assumed to be necessary for first training;
D) synthetic/rewrite/perturbation pairs solely for explicit synthetic-domain semantic training or diagnostic proxies; no deployment calibration.
Volunteer sampling must not use private workspace files. Use approved disposable directories and invented filenames. Obtain informed consent, data handling/retention and any university ethics/instructor clearance if required. Pseudonymize IDs and do not commit raw personal audio to GitHub.

## What the two heads mean
- `y_sem=1`: predicted intent/slots/proposal are consistent with the **recognized observed_text** as independently annotated. Labels on ASR-corrupted text are unknown until the observed text is checked. A gold original transcript alone does not make this label 1.
- `y_task=1`: the genuine frozen upstream proposal fulfills the **original independent request goal** with correct desktop intent, required slot values, approved entity IDs and valid starting workspace. Can be 0 despite a plausible observed-text match when ASR dropped negation or a name.
- Null/unknown label is not 0. Train with per-head known-label masks. `NO_ACTION` and `OOS` never execute.
- The **original goal is an offline annotation/evaluation field only**. At runtime the verifier never sees `original_goal`, hidden transcripts or a human label.
- A non-executing Lab can score candidate proposals; independent Windows postcondition acceptance is a separate product experiment.

## Minimum record fields (JSONL schema concept)
`case_id`, `family_id`, `split`, `profile` (SLURP/Desktop),
`source`, `source_version`, `source_license`, `provenance` (public_real, human_desktop_text, consented_desktop_speech, synthetic_proxy),
`speaker_id` or null, `audio_ref` or null (private), `reference_text`, `observed_text`, `observed_text_reviewed`,
`original_goal` (intent, required role values, intended target entity IDs, expected postcondition; **offline only**),
`workspace_snapshot_id`, `workspace_version`, `parser_backend` (qwen/distilbert),
`asr_model_sha`, `nlu_model_sha`, `adapter_sha`, `resolver_sha`, `verifier_sha`, `proposal_fingerprint`,
`proposal` (selected intent, slots/offsets, resolved IDs, candidates, uncertainties),
`y_sem` (0/1/null), `y_task` (0/1/null),
`label_source`, `reviewer_id` (pseudonymous), `review_status`, `adjudication`,
`feature_values[12]`, `feature_missing[12]`, `result_reason`.
Calibration scored rows additionally require `head`, raw `logit`, true independent `label`, and `calibration_eligible=true` only after review and provenance checks.

## Exact data-production sequence
1. Pin ASR, Qwen adapter, T36, resolver, Windows workspace snapshot, decoder/normalizer, hash and seed. Never train/choose these upstream versions on the verifier reserve or final holdout.
2. Define source domains separately: SLURP-public semantic/ASR; Desktop natural text; optional Desktop natural speech; Desktop synthetic stress. Keep native public SLURP label profile separate from Desktop 8/5.
3. Freeze unique case/family/group split *before* training, TTS/noise variations, model selection or label enrichment. Avoid speaker/wording/file-layout duplicate leakage.
4. Record independent original goals, valid starting workspace and expected postcondition **before** inspecting model predictions. For consented recordings, capture typed/written goal once and record speech afterwards.
5. Generate **genuine** ASR and NLU model predictions, not hand-edited substitute proposals, and preserve versioned outputs/latencies. Include cases that yield both correct and incorrect proposals; collect diverse errors, do not silently discard hard cases.
6. Separately annotate observed-text semantic consistency and original-goal task correctness, including exact entity IDs. Blind/double-review a subset and adjudicate disagreements; unknown labels stay null.
7. Export grouped `verifier_reserve` training data, disjoint `model_selection`, `temperature_calibration`, `policy_selection`, `held_out_test`. At minimum ensure the original proposal's task support gate separately on each profile: reserve and combined temperature/policy >=100 positive AND >=100 negative requests, >=30 families per outcome; each temperature and policy subset must include both labels. If this fails, no live calibrated Q_task claim.
8. Train semantic head and task head with masked BCE, independently tracked known counts. Retain text-only, numerical logistic regression, concatenation and interaction controls. Include 3 seeds for full interaction and best control where viable.
9. Fit temperature on calibration split using actual scored logits, select thresholds by negative-accept cost/utility on separate policy set, then score **untouched** held-out test: reliability diagrams, Brier/ECE where supported, risk–coverage, false acceptance on invalid input, accepted wrong-entity rate, first-pass vs post-clarification success, latency and class denominators.
10. Package checkpoint SHA + tokenizer + 12-feature schema + missing-value rules + profile-specific overlay/calibration IDs. Run the chosen release with the standalone Calibration Lab (no OS actions) then user-approved Windows acceptance.
11. Implement fresh post-clarification neural scoring on revised proposal. Bind request/observed text, workspace version, model fingerprint and proposal fingerprint; if independent calibration is not valid, explicitly output `Q_task=null` and use semantic/hard-rule fallback.
12. Keep review/confirmation for file mutation and fresh OS read checks even when score is high. Never auto-run Windows file actions from calibration/benchmark results.

## Key failure modes to test
- Recognized text correct but NLU chose wrong file (`Q_sem=0`, `Q_task=0`).
- Spoken negation lost by ASR: observed text says move; original goal says do NOT move (`Q_sem` can be high, `Q_task=0`). Model may miss this unless ASR uncertainty/available features encode the evidence: report the irreducible limitation explicitly.
- Wrong filename recognized but semantically plausible (`Q_sem` high, `Q_task=0`).
- Incomplete proposal, ambiguous IDs, missing file, wrong workspace state: no automatic execution; ask/reject, independently annotate.
- Clarification changes target ID: old verifier score is stale; re-score the new proposal with new fingerprint, revalidate current workspace and require approval.
- Qwen has no DistilBERT joint BIO/intent posterior probabilities: mark missing numerical fields, do not invent probability values. Train/calibrate separate producer domains if needed.

## V3 immediate evidence baseline
- Existing `src/verifier/model.py`: text/numeric/fused architecture + masked loss.
- Existing `src/verifier/task_training.py`: offline task-head fit routine; existence is not successful integrated training.
- Existing `src/verifier/task_support.py`: explicit positive/negative and family support checks.
- Existing `src/verifier/runtime.py`: semantic scorer; current production task score is not fully deployed and supported.
- Existing `src/desktop_app/service.py`: post-clarification original scores invalidated and marked `not_scored_after_clarification`; new scoring absent.
- Existing `scripts/verifier_candidate_queue.py`: synthetic proxies explicitly `calibration_eligible=false`, `human_reviewed=false`, `real_asr=false`.
- Calibration Lab commit `980ac693`: smoke 18, balanced 256, stress 800 and corrected Entity metrics; not a real-voice test.
- No new training, measurement, participant recruitment or model promotion is asserted by this document.

## Ethics and documentation
Public datasets: store source name, stable URL/version/hash, license and original dataset split. Do not upload copyrighted raw archives without permission. For human participation: obtain explicit informed consent, specify opt-out/deletion mechanism and retention, use anonymized IDs; check supervisor/university requirements before collecting identifiable speech. Commit only privacy-reviewed annotations and aggregates, never raw participant audio or private filenames.

## Stage-2 source audit amendment — 2026-11-19 (do not alter gold labels)
See `docs/V3_DATASET_AUDIT_20261119.md` and `research/data_registry/v3_source_registry_20261119.json`. The frozen Balanced/Stress synthetic source suites are **not independent**: all 256 Balanced cases recur in Stress, 112 have inconsistent split assignments between suites, and exact utterance strings are duplicated across Fit/Calibration/Holdout within each suite. Even within-suite family disjointness is insufficient to claim a blind external test. **Do not promote either source to trained/calibrated task-head deployment evidence or relabel its generated synthetic oracle as human original-task gold.**

Before future original-goal gold collection or Verifier model training: unify leakage groups globally across all sources/suites by original user request, normalized observed text, generator-template family, entity/workspace scenario, speaker/session/recording and derived ASR-augmentation. Freeze a disjoint group partition to `verifier_reserve`, `model_selection`, `temperature_calibration`, `policy_selection`, and `held_out_test`. Keep SLURP native intent/entity labels separate from Desktop eight-intent labels; EdAcc remains a real-ASR transcript source unless Desktop task annotations are independently created. Track license and source checksums per input profile; marked unknown means **not approved to claim complete**. The current Q_task deployment status remains unsupported.
