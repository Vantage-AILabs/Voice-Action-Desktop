# Isolated Model Lab and future fine-tuning

The Model Lab tab has separate model instances, local release inspection,
independent load/unload and inference checks. It has no execution service, no
training button and no automatic promotion to daily operation. Save a release
selection explicitly and reload daily models to apply it. Avoid simultaneously
loading duplicate GPU models; daily loading unloads the Lab automatically.

## Separate future workflows

No training has been started. Before future work, create a new experiment directory
outside the active release and an immutable manifest using the template in
`configs/desktop_app/future_training_manifest.json`. Fill every placeholder and
save it under an explicit `02-experiments/<component>/<new-run-id>/` directory.
Never write experiment outputs into `03-releases`, an active adapter, or a selected
T36/Whisper/Verifier directory. Do not reuse inspected final tests for selection.

| Component | Future inputs / training | Separate checks before release |
| --- | --- | --- |
| Whisper | Existing ASR manifests/audio and frozen splits; original acoustic training recipe, optional LoRA or critical-span weighting | Transcript/critical-span metrics, guard regression checks, CT2 export hashes, Windows microphone acceptance |
| Qwen LoRA | Audited Qwen 03 recipe, exact `Qwen/Qwen3-4B-Instruct-2507`, existing rank-8 adapter lineage, JSON intent/slot examples | JSON/schema validity, intent/slot exactness, negation and OOS, resolver compatibility and independent holdout |
| DistilBERT T36 | Existing joint intent/slot labels and BIO decoder contract; separate parser experiment | Intent, typed spans, joint exact, boundary and no-gold errors, portable release helper parity |
| Verifier | Role-blend base plus explicit task-overlay lineage, real producer evidence and clearly labeled synthetic records | Bound evidence/schema, conditional task gate, calibration split, risk/coverage and untouched evaluation; synthetic calibration cannot promote real execution |

Promotion is a separate manual decision after evaluation. Retain the previous
release, write new hashes/manifests, inspect and infer in Lab, then explicitly
select the release for daily setup. Keep OS approval roots/apps and confirmations
independent of all model training and release selection. There is no app feature
that launches a trainer or accepts training output as execution authority.
