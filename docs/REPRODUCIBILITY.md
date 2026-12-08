# Reproducibility and validation plan

Status: planned; no new benchmark or native execution result is claimed.

## Research evidence

| Component | Measurements to record |
| --- | --- |
| ASR | WER, CER, clean/noisy and critical-span accuracy on an independent approved split |
| Joint NLU | Intent accuracy, typed span precision/recall/F1, joint exact match and ASR-error robustness |
| Entity resolution | Exact grounded target accuracy, ambiguity and missing-target behavior |
| Verifier | Semantic/task evidence, calibration metrics, risk–coverage, abstention and unknown handling |
| End-to-end execution | Action-specific postconditions, failures, rejection, cancellation and stale target behavior |

Report exact model hashes, source commit, training/evaluation split hashes, seeds, environments, hardware, sample counts, baseline definitions, metrics scripts and limitations. Keep selection and calibration data separate from holdout. Synthetic evidence is not proof of real-world task calibration. Do not promote historical experimental notebooks or metrics to the current product without validation.

## Software validation

Use a disposable Windows x64 workspace, trusted model assets and recorded CPU/CUDA runtimes. Test all six supported actions and NO_ACTION/OOS, microphone and text, clarification, cancel/replay, collisions, outside-root targets, stale paths, malformed archives, optional automation, offline/network behavior and temporary audio cleanup. Record installed source hash and outcomes. The native acceptance harness requires original verified WAV and staged runtime/model inputs.

The source-only launcher builder and the 1.0.5 offline Lite/Full builder are different. The latter depends on original R2 stages, locked wheels, model archives, an accepted WAV and Inno Setup. Reconcile historical manifest hashes with the approved export; regenerate the public inventory without rewriting historical provenance. Verify installer signatures, checksums, clean installation/uninstallation and exact payload contents. See docs/RELEASE_REVIEW.md.

No CI pass, runtime success, model redistribution approval or final scientific metric is implied by this plan.
