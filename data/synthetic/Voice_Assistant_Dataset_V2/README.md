# Voice-to-Action Assistant — Synthetic Desktop Dataset V2

A **ready-made, reproducible text-only** dataset for semantic verifier development, NLU robustness tests, and dialogue-routing fixtures. No microphone recordings, manual voice tests, or TTS jobs were needed.

## Files

| File | Count | What it provides |
|---|---:|---|
| `original_goals.jsonl` | 1,520 | Programmatically generated commands and original intended intent/slots. Two reference paraphrases per goal. |
| `semantic_pairs.jsonl` | 6,080 | Paired observed-text *simulations* and candidate proposals, with deterministic `y_sem` (3,040 positive / 3,040 negative). |
| `dialogue_cases.jsonl` | 360 | Fictional no-execution cases for duplicate files/apps and missing destination clarification. |
| `manifest.json` | 1 | Provenance, count/split summary, hashes, overlap audit, limitations. |
| `generate_dataset.py` | 1 | Reproduce the dataset deterministically. |
| `validate_dataset.py` | 1 | Verify hashes, labels, uniqueness, split membership and expected route fixtures. |

## Split allocation (family-disjoint at the request-parent ID level)

| Split | Goals | Semantic pairs | Dialogue cases |
|---|---:|---:|---:|
| verifier_fit | 640 | 2,560 | 60 |
| verifier_reserve | 280 | 1,120 | 60 |
| model_select | 160 | 640 | 60 |
| temperature_calibration | 160 | 640 | 60 |
| policy_tuning | 160 | 640 | 60 |
| final_test | 120 | 480 | 60 |

Each of the eight intents (`OPEN_APP`, `FIND_FILE`, `CREATE_FOLDER`, `COPY_FILE`, `MOVE_FILE`, `RENAME_FILE`, `NO_ACTION`, `OOS`) has 190 original scenarios. Each original scenario has four semantic proposals (two positives, two deliberately wrong). The wording templates are split-specific, but limited in diversity. These are not 1,520 independent grammar families and cannot be represented as such in risk-support claims.

Files/filenames in examples are *spoken aliases* (e.g. `cedar budget 3000 dot pdf`), not real local filesystem paths. A later resolver must map them to a fictional test workspace or an independently approved local registry. Synthetic entity names never grant permissions.

## Critical distinction: synthetic semantic labels vs. real task correctness

`y_sem=1/0` labels deterministic reference-text/candidate agreement for **synthetic** text. A `y_sem` label has not been reviewed against human speech or observed ASR output. Pairs with changed arguments may fail the current verifier's strict runtime slot-provenance gate; don't force them through it as if they were trusted frozen-model proposals.

`y_task`, `semantic_logit`, `task_logit`, `q_sem`, `q_task`, `producer_config_ids` are intentionally **null**. They must come from actual, pinned ASR/NLU/Resolver/Verifier model runs joined to the independent original goal and approved workspace state. No original-task correctness results have been fabricated.

**Do not fit production temperature or no-confirmation execution thresholds directly on the 6,080 synthetic pairs.** Calibration and policy require the *real score-stage distribution* from frozen producers, representative failure modes, independent labels and held-out evaluation. An audio-free *automated* Qwen/Resolver evaluation can be built later, with an explicit text-only coverage limitation; automatic TTS/ASR is another future option that requires no user recording.

## Validation (optional; no model weights or GPU needed)

```
python validate_dataset.py
```

The validator only reads files and checks manifest integrity. Regenerate deterministically with `python generate_dataset.py` (overwrites the generated JSONL files in this folder). Source labels, generation seed, provenance and SHA-256 checksums are recorded in `manifest.json`.

## Integration note

This is an auxiliary dataset, **not a drop-in replacement** for the existing Desktop partition files (`verifier_reserve.jsonl`, `temperature_calibration.jsonl`, etc). The existing runtime and `src/verifier/task_labels.py` require trusted `ActionProposal` IDs, actual producer evidence, canonical original goals and resolver state; those do not exist in this synthetic text-only export. Keep it separate until a versioned adapter/evaluation pipeline is implemented. Treat the `final_test` subset as locked during experimental comparisons.
