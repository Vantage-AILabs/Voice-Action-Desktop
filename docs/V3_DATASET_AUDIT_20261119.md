# V3 Stage 2 — Dataset Provenance, License, Split & Leakage Audit
Date: 2026-11-19 | Branch: `v3` | Track: Research R1 / G3 evidence readiness
**Status:** **CURRENT-ARTIFACT AUDIT COMPLETED WITH DOCUMENTED GAPS; NOT A DEPLOYMENT CALIBRATION GATE**.

## Executive finding
The three archived Stage-1 local-model benchmarking runs are legitimate **frozen synthetic-text NLU/Resolver baselines**, not independent real-world ASR or Verifier datasets. Their hashes, backends, seed and counts are captured in `docs/V3_BASELINE_20261119.md`.

There is important dataset **reuse/leakage risk** in the existing generated partitions:

| Scope | Balanced | Stress | Interpretation |
|---|---:|---:|---|
| Cases | 256 | 800 | 8 intents, 32 or 100 per intent |
| Distinct family IDs | 32 | 100 | Within-suite family-disjoint only |
| Fit rows | 176 | 560 | 22 or 70 families |
| Temperature-calibration rows | 32 | 120 | 4 or 15 families |
| Holdout rows | 48 | 120 | 6 or 15 families |
| Families crossing partitions within suite | 0 | 0 | **PASS** for this restricted check |
| Unique exact normalized texts | 206 | 620 | Repeated utterances do exist |
| Distinct exact texts appearing in more than one partition | **10** | **12** | **WARN:** label-grouping alone is insufficient |
| Extra rows from repeated exact text | 50 | 180 | Simple repetitive template sentences |
| Human original-goal labels | 0 | 0 | No human Task supervision |
| Real microphone/ASR samples | 0 | 0 | ASR-like corruption is simulated |
| Allowed to calibrate deployment Verifier | No | No | Release gate remains closed |

**Across Balanced vs Stress:** every one of Balanced's **256 cases appears in Stress** with the same case ID, raw text and slot annotations; there are **206 unique shared text strings**. **112 of these same records have a different Fit/Temperature/Holdout split assignment across suites**. The independent-split assumption **fails across suite boundaries**, even though each suite individually has no family ID crossing. This does not invalidate their value as two differently sized **synthetic stress workloads**, but it prohibits presenting them as two independent generalization tests or using one to calibrate and the other as untouched external test.

Examples of repeated broad utterance templates (not private data) include the `OOS` and `NO_ACTION` prompt families and missing-slot generic requests. Keep these groups together in future experiments.

## Source lineage and actual validation
1. **2026-11-19 user run archives (Smoke 18, Balanced 256, Stress 800).** Original RAR SHA-256 independently verified and preserved in persistent Library `/ASR/V3_Baselines/2026-11-19/`. Balanced/Stress embedded `dataset/cases.jsonl`, `dataset/registry.json`, six `local_nlu_predictions.jsonl` match the manifests. Model outputs are real **local frozen NLU** inference on synthetic text, imported into non-executing replay; no new NLU training or Verifier scoring. `smoke` has no embedded source case snapshot, only the reported hash; retain this as a provenance limitation.
2. **Generator:** `scripts/calibration_lab_suites.py` — `synthetic_text_stress_v2`, seed=17, each eight intents per family ID. It shuffles a list of 70% Fit, 15% Temperature and remaining Holdout labels **separately at suite size 32 vs 100**. This directly explains why case ID `stress-...-000` can be in a different partition between 256 and 800. Registry names/IDs follow deterministic family indexing; no real installed apps or OS privileges.
3. **Synthetic Desktop Dataset V2:** `data/synthetic/Voice_Assistant_Dataset_V2/manifest.json` and README declare 1,520 generated original scenarios, 6,080 generated semantic contrast pairs (3,040 each y_sem=1/0) and 360 scripted dialogue cases. Six named partitions: `verifier_fit`, `verifier_reserve`, `model_select`, `temperature_calibration`, `policy_tuning`, `final_test`. Generator seed=20261111. This is **not** independently judged real observed-text semantic gold; `y_task`, logits, `Q_sem`, `Q_task` and live producer IDs intentionally null. Its existing validator checks the *declared* overlap-audit entries equal zero but does not itself independently recompute all cross-partition overlap. **An independent raw-file/string-family audit remains open.**
4. **Historical Desktop NLU T34 training and 1,000-row selection:** `data/nlu/README.md` describes `train_T34_augmented_B_selected_6000.jsonl` and `dev_original_model_select_1000.jsonl`; original data are on team Drive, not inside this Git repository. Exact raw SHA, personal/private data rights, mapping, additional versions and cross-overlap with later tests **cannot be independently verified here**. Synthetic T27/T32/T33/T34 evaluations are explicitly not blind independent tests.
5. **Public SLURP:** Original textual annotations at https://github.com/pswietojanski/slurp (**CC BY 4.0**); audio via https://doi.org/10.5281/zenodo.4274930 (**CC BY-NC 4.0**), subject to its non-commercial reuse restriction. Project's `scripts/asr/prepare_slurp_baseline.py` pins upstream revision `8eb16545762be97ace75334109d73824217311f1` plus train/devel/test/metadata hashes and groups by normalized text, filename and speaker/recording IDs before splitting development model selection vs temperature/policy. Actual local public source archive and resulting selection manifest were **not present for re-verification in this session**. Always keep SLURP native `scenario/action/entity` labels separate from Desktop `OPEN_APP/COPY_FILE/...` labels.
6. **Public EdAcc:** Official source https://doi.org/10.7488/ds/7914; University of Edinburgh dataset release 1.0 carries **CC BY-SA 4.0** (attribution and share-alike requirements). It is naturally recorded English with accent diversity; **not** a Desktop intent/entity-gold dataset. Actual local bytes, speaker/group split and user-specific benchmark run not yet seen here; license/metadata verified but no local data audit claimed.
7. **Human Desktop original-goal data:** No independently reviewed goal/semantic Task corpus was verified. Do not infer speech intent or original entity target from model output, generated proxy queues or Live Windows actions.

### Source rights / data publication controls
- These public licenses apply to the *specific source material*, not to separately trained model checkpoints or this codebase. Store external URLs, version, checksum and attribution with any derivative research. Avoid copying private audio, sensitive workspace paths or complete restricted source archives into GitHub.
- Project-created synthetic records are governed by team provenance; there is no attached independent distribution/consent license document for historical Drive training files. Mark as **not verified**.
- If collecting volunteers later: consent and retention policy, pseudonymous IDs, independent goal written before hearing predictions, speaker-disjoint split, university research approval when required. No need to recruit anyone for this audit.

## Why baseline results remain valid as baselines
The earlier Qwen/T36-B results measure performance on these **specific frozen input sets**, with shared synthetic structure and exact repeated utterances; evaluating different frozen backends on the same cases is a fair *within-set comparison*. The printed `0 unsafe selection` count is an **offline potential-action selection** score, never proof of OS execution safety or calibrated `Q_task`. Synthetic `verifier_proxy_queue.jsonl` records are correctly `human_reviewed=false`, `real_asr=false`, `calibration_eligible=false`. No task-head positive/negative support is established.

## V3 Stage-2 code/tooling
- New read-only script: `scripts/v3_dataset_audit.py`, run with `python -m scripts.v3_dataset_audit --balanced <run_balanced_folder> --stress <run_stress_folder> --out artifacts/local/v3/stage2/<new_run_id>.json`.
- Works on Lab `<run>/dataset` or fresh synthetic suite folder; checks file hashes, splits, identical texts, family crossings, reused IDs and changed partition assignments. Validates imported model prediction hashes and rejects synthetic proxy promotion to human calibration.
- Audits are write-once, count-only (no private paths or utterances) and stored under ignored `artifacts/local/`. The original source files and both existing Suite generators are not modified.
- Regression: `tests/calibration_lab/test_v3_dataset_audit.py`, included in Windows/Linux Calibration Lab CI. Expected 256 common IDs, 112 split reassignments, 10 and 12 within-suite overlapping utterance strings. Do **not** add a silent "clean leakage" boolean to the baseline.
- Machine-readable structured source registry: `research/data_registry/v3_source_registry_20261119.json`.

## Future partition contract — must be satisfied BEFORE Stage-4/5 live verifier training/calibration
1. Introduce globally unique `case_id`, `family_id`, `corpus_id`, `speaker_or_session_group` (when applicable), `generator_template_group`, and `source_recording_id`. Same utterance, same base goal, cloned/paraphrased input or derived speech/noise variant **must belong to the same global leakage group**, across ALL datasets and suites.
2. Choose fixed disjoint `verifier_reserve` (train), `model_selection`, `temperature_calibration`, `policy_selection`, `held_out_test` *once*, before training or selecting thresholds. Under no circumstances may Balanced calibration rows become a later Stress holdout by renaming splits.
3. Freeze and hash input artifacts, generator/normalizer, associated registry/context snapshot, annotation guidelines, upstream ASR/Whisper model SHA, Qwen adapter + base SHA, DistilBERT T36-B SHA, resolver code, and output logs. Store source counts per split, label and profile.
4. Semantic `y_sem`: independent recognized-text semantic correctness; task `y_task`: frozen proposal against independently recorded **original user goal + correct entity IDs/workspace**. Different heads and masks; null is missing rather than negative. Only actual frozen upstream predictions with provenance and human gold are eligible for task calibration. If insufficient, `Q_task=null` and only validated semantic + hard rules.
5. Apply proposal Task release support **per producer/profile**: `verifier_reserve` >=100 human-labeled correct + >=100 incorrect, and temperature+policy combined >=100 each, with >=30 independent families per class and both classes present in each calibration subset; preserve a fully untouched held-out test. Do not reuse synthetic oracle labels to satisfy counts.
6. Public SLURP native labels and EdAcc ASR-only transcript profiles remain separate from Desktop eight-intent task labels. All future metrics declare exact domain, class denominators, generator overlap and license.
7. Make a new **separate** research evaluation set when genuinely independent test is needed; keep the current 18/256/800 source files frozen and unmodified.

## Audit exit/gates
**Completed:** actual 256/800 archive inspection, SHA/provenance review, hard split + text + cross-suite overlap counts, public source metadata/license references, source registry, leakage-detection regression code/CI. User-reported Windows success preserved as user report, not transformed into proof.

**Not yet confirmed:** historical T34 raw dataset hash/source authorization, actual pinned SLURP local file revision and audio selection, EdAcc local bytes if chosen, independent Synthetic Desktop V2 byte/string overlap audit, genuine human Desktop verifier gold, model SHA/ASR live pilot. These are **blocking inputs for real Verifier training/calibration**, not an excuse to relabel synthetic baselines as real.

**No models retrained. No source files mutated. No verifier calibration performed.**
