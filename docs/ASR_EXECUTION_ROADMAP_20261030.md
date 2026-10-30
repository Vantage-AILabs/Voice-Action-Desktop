# ASR execution roadmap and active-data register

Date: 30 October 2026, Europe/Istanbul. Owner: Barbod.

This is a sequencing and cost-control amendment requested by Barbod after reviewing unnecessary pre-training TTS expenditure. It preserves the report's model roles, independent verifier reserve and final benchmark design. It supersedes earlier “finish Desktop test before training” next-action instructions. It does not certify draft labels or claim a completed benchmark.

## Immediate operating decision

- Pause further Desktop TTS after a verified batch. Do not start another TTS job automatically.
- A connected Runtime may still be running: Drive inspection is not process control. The user must stop the Colab cell and disconnect/delete the Runtime if it is no longer needed.
- Do not run the historical notebook top to bottom. Restore only the environment and inputs needed for the next concrete operation.
- Do not regenerate the 10,000 Kokoro clips, 200 review clips, source annotations or audited SLURP audio.
- Completing Melo's 2,000 test clips is not a prerequisite for the first baseline or upstream fitting.

## Evidence and current limits

| Item | Current evidence | Role |
|---|---|---|
| Pinned Turbo load, LoRA, gradients, save/reload/merge and CT2 fixture checks | Technical pilot passed; two fixture updates | Historical technical evidence, not generalization |
| SLURP 20-update control | Completed before fit/reserve allocation | Historical; never initialize the main producer from this adapter |
| SLURP fitted-data allocation | 40,181 fit audio references; 10,026 reserve; separate connected families | Reuse for fitting versus excluded-family verifier predictions |
| SLURP audio audit | 72,395 decoded files; no decoder failures; exact-PCM audit recorded | Reuse existing checks; no new full decode unless bytes change |
| Desktop text/labels | 12,000 candidates, rule-derived spans; independence not certified | Candidate data, not human gold |
| Desktop Kokoro | 10,000 produced: 6,000 fit, 2,000 reserve, 1,000 selection, 500 temperature, 500 policy | Reuse; fitting uses fit only |
| Kokoro numeric QC | 9,999 original passes; one additive gain repair passes | A consumer must apply the overlay to obtain 10,000 numeric passes |
| Human review | 16 review clips confirmed in chat; remaining full review waived by user | Never relabel the cohort “human reviewed” |
| Melo | 34 review clips passed numeric QC; full test generation incomplete | Deferred final-test acquisition |
| LibriSpeech, noise/RIR acquisition, dev subpartitions | No completed implementation verified in this audit | Specific remaining inputs, not “ready” |
| Main matched training/evaluation runner | Not implemented/validated as complete | Next engineering work |

Current Drive inspection found 24 final-named Melo batch folders (batch-0000 to batch-0023), corresponding to a nominal 192 requests. Their contents were not all rehashed in this inventory and no final completion receipt was present. Generation can advance after this observation; this is not a live progress monitor.

## Execution order

### 1. Freeze the small evaluation view and run the frozen-base baseline

Use existing real SLURP audio. Materialize the official-dev family allocation once: model selection / temperature / policy, with seed 17 and the planned approximate 60/20/20 allocation. Exclude dev groups connected to final-test families from fitting/selection/calibration use; retain original source annotations and disclose exclusions and realized class coverage. Do not inspect test ASR results to make those decisions.

Select one bounded, deterministic, class-covered model-selection subset for the first timing/scoring check. Fix its IDs before inference. Run the pinned, untouched Turbo base with fixed decoding and scoring. Store predictions, WER/CER, input duration, elapsed time and actual GPU/memory evidence. This gives a real baseline before another paid training run.

Use a tiny subset to debug scorer/normalization first. Then use the same frozen selection view to compare later checkpoints. A fixture transcript or the old 20-update loss is not this baseline.

### 2. Close only the missing main-training inputs

- Reuse SLURP fit manifests and existing critical masks. Keep reserve, dev/calibration and test out of updates.
- Review Desktop fit-family/goal/critical-label validity against the already-authored templates and manifests. Resolve concrete failures, record the user's waived listening review, and do not silently promote rule proposals to gold. Family certification remains open until this audit has evidence. Regenerate audio only for an actually changed reference.
- Apply the single Kokoro gain overlay in the dataset resolver. Assert exactly one replacement and bind it to the original request/audio hashes.
- Acquire the fixed <=2,000 LibriSpeech replay utterances and required noise/RIR sources once, using source manifests and hashes. Do metadata/selection work on CPU without occupying a paid GPU; never stream unbounded corpora just to profile a batch.
- Freeze source/room/noise identities before augmentation. Retain clean speech and use the declared training SNRs. Avoid MUSAN/RIRS cross-source overlap.

The planned main experiment remains SLURP/Desktop/LibriSpeech 70/20/10 and matched clean/noisy sampling. Removing replay or augmentation requires an explicitly recorded protocol amendment; a SLURP-only experiment must not be reported as the planned main control.

### 3. Profile the actual training path before committing its budget

Build a configuration-driven mixed-source runner with the existing tested per-example weighted loss, EOS/padding rules and pinned base/new adapter. Test a real mixed-source forward/backward batch without an optimizer update, then verify checkpoint state/RNG/sampler restoration. Reuse earlier evidence where unchanged; do not repeat export/merge/TTS pilots here.

Measure step time, effective batch, GPU type, peak memory and checkpoint overhead. Report projected cost as an estimate based on these measurements. Give each job a hard update/wall-time ceiling and checkpoint cadence. A short initial training segment counts toward the intended run only when data, schedule and sample order were frozen beforehand; otherwise label it a disposable pilot explicitly.

Do not promise a wall-clock duration before this measurement. Do not run CPU synthesis inside a paid GPU session as a default scheduling choice.

### 4. Fit the matched control, then the weighted variant

Start the actual lambda-0, seed-17 control from the fresh pinned base and fresh rank-8 adapter, with the declared training configuration. The starting protocol is effective batch 16, 1,500 updates and model-selection checks every 250 updates; validate feasibility from the profile rather than expanding the budget.

Then compare the planned weighted condition on the same fitting IDs, schedule, initialization, source mixture, augmentation distribution and decoding/scoring. Log lambda and every difference. Use model-selection results, not final test, for checkpoint/configuration choice. Keep remaining lambda/seed comparisons within the original bounded experiment budget; no unplanned sweep or extra exploratory full training simply to show activity.

### 5. Finish deployment and excluded-family downstream evidence

After selecting upstream settings: fix export/precision/decoding, measure actual local latency, and generate real verifier-reserve predictions/features. Never refit on fit+reserve afterward. Producer changes require regeneration of downstream predictions and calibration.

Complete the deferred Melo test acquisition and external/negative-audio evaluation inputs before the final benchmark freeze. Quality rules remain independent of ASR success. Unfinished test acquisition does not block stages 1–4.

## Active paths relative to the project Drive root

- SLURP fit/reserve: 01-datasets/processed/v001/slurp-fit-reserve-v1-20261029T151926Z-b5c87b66
- SLURP matched labels: 01-datasets/processed/v001/slurp-matched-view-20261029T150720Z-ae189aba
- SLURP masks: 01-datasets/processed/v001/slurp-token-masks-v2-20261029T150310Z-98246f40
- SLURP processor/preparation: 01-datasets/processed/v001/slurp-lambda0-prep-20261028T180632Z-8e75c662
- Desktop annotated candidate: 01-datasets/processed/v001/desktop-critical-candidate-c442a262d54f
- Voice/seed plan: 02-experiments/asr/desktop-synthesis-plan-9a2678bbfe3ad9be-aa62c180
- Kokoro audio: 02-experiments/asr/desktop-kokoro-candidate-audio-19d1b5b2cbfb-69b583fe6bfa
- Required additive repair: gain-repair-v1-3ed07a5134ac inside that Kokoro run
- Repair manifest SHA-256: 3ed07a5134ac4f891aa69c3c58962fd9a9f4226ab7e8d7b69a1ddcaf9efd3963
- Partial Melo: 02-experiments/asr/desktop-melo-candidate-audio-19d1b5b2cbfb-e51845dd3418
- Review sources retained for reuse: desktop-kokoro-review-19d1b5b2cbfb-4c027f3f1666 and desktop-melo-review-19d1b5b2cbfb-420b4daf89d3 under the same ASR folder

Personal backups retain their existing experiments/asr and datasets paths. No personal account identifiers are included in this shared document.

## File disposition

Physically archived, in both project and personal ASR folders, under _archive_setup_diagnostics_20261030:

- tts-install-diagnostic-58bedaaf7c25
- desktop-melo-review-failure-f00b44be7cc9

The original folder IDs, contents and names were retained. These are closed diagnostics, not active checkpoint inputs. Archive child listings were checked after the moves. This is organization, not a claim of reclaimed storage.

Historical drafts, pilots and old mask versions remain at their original paths and are not current training defaults. Moving them would risk breaking hard-coded notebook paths or provenance. Keep raw source archives, the two intentional backup copies, original audio, seeds, manifests, optimizer checkpoints and repair provenance. No large data/model deletion was performed.

Source/helper files are small; deleting them saves negligible space and damages reproducibility. Colab temporary environments disappear with the Runtime and should not be copied into Drive. Do not launch a new paid Runtime merely to clean its temporary files.

## Required statement before each expensive operation

Record the immediate purpose, exact input/output identities, why it is needed now, measured speed/estimated duration, resource choice, stop limit and resume path. If the same verified output already exists, load it. If an optional task can wait without compromising an experiment, defer it. Any remaining uncertainty or protocol deviation must be explicit; “all ready” is not an evidence label.
