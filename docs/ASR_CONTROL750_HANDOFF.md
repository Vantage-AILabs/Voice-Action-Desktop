# ASR integration handoff — 2026-11-06

## Current integration candidate

Control step 750, base openai/whisper-large-v3-turbo, revision
41f01f3fe87f28c78e2fbf8b568835947dd65ed9.
Training ceiling was 5000; stopped at 1500 because of
persistent_development_guard_regression. Do not resume merely to reach the ceiling.

CT2 FP16 package: Control750-CT2-FP16-9b107311dd8a.zip
SHA-256: 919c8ee07873dd08aac843d3640af76a7de739020563010b568468f202837a44
Project Drive: 03-releases/asr/control0750-ct2-fp16-9b107311dd8a/
Personal backup: releases/asr/control0750-ct2-fp16-9b107311dd8a/
Keep original export metadata immutable; its windows_gpu_validated=false records export-time state.

## Observed Windows evidence

User-supplied terminal output: RTX 3070 Ti Laptop, faster-whisper 1.2.1,
CTranslate2 4.8.5, CUDA float16. Two development fixtures matched CPU export
text over three repetitions each. Load 3.148 s, warm median 0.471 s,
warm maximum 0.484 s. Report remains on the user's computer:
artifacts/local/asr/windows-control750-8fc3ad07/result.json.
Microphone sample recognized 'open calculator', inference 0.427 s after
5 seconds of capture. Additional manual trials were reported correct by the user;
no formal sample count or accuracy estimate is inferred.
These are smoke/integration observations, not final benchmark or Pipeline latency.
Local reports/audio have not been uploaded from the user's computer by this change.

## Use

Install the existing local environment plus sounddevice. From the repository root:

    .\.venv\Scripts\python.exe -m scripts.asr.control750_gui

Select microphone, select 3/5/8 seconds, click Record and transcribe.
Model is verified and loaded once per application session. Audio and ASRResult
are saved under artifacts/local/asr. Nothing is executed on the desktop.
Old terminal launcher can remain as a diagnostic; do not run both model processes
simultaneously on the 8 GB GPU.
GUI compilation and a mocked runtime/contract persistence test passed locally.
User confirmed the GUI works on Windows on 2026-11-06; screenshot shows it ready.
A small-window layout issue clips the recording button; maximize as a temporary workaround.
This confirmation is manual smoke evidence, not a formal accuracy benchmark.

## NLU handoff

Use src.shared.contracts.ASRResult, schema 0.1. Preserve request_id and
recognized_text exactly. critical_word_confidence stays null. avg_logprob and
no_speech_prob are raw evidence, not calibrated correctness probabilities.
An 'ok' status means text exists, not that the semantic command is correct.
No changes to shared contracts or teammate modules are included.
Changing backend, precision, decoding or producer requires downstream feature
and calibration compatibility review.

## Retention and organization

Keep 01-datasets immutable inputs, split manifests, audio patches and hashes.
Keep 02-experiments/asr training plans, bundles, evaluation reports, checkpoints,
optimizer/resume state and existing diagnostic archive. Keep weighted/control
comparisons even when a checkpoint is not selected: they are research evidence.
Keep selected adapter plus CT2 package and metadata in 03-releases/asr.
Keep scripts/docs in Git; large weights, private microphone WAVs and local runtime
artifacts stay outside tracked source. Preserve the user's existing .gitignore.
Do not rename/move experiment folders: existing runners resolve their paths.
No checkpoint or dataset deletion is justified by filename alone.

## Remaining work

1. GUI smoke validation completed by user. Local dependency freeze included in backup.
2. Local backup created: asr-local-20261106-202855.zip.
   User-reported SHA-256: 0f3b5ff74cd319c652795fe57e1ce6e1728df45a89a91fc60bc5e1ea51033a53.
   Contains local ASR artifacts, microphone recordings, environment freeze and Git identity.
   Cloud upload and archive integrity readback are not yet verified.
   Store this private microphone backup in the personal backup area; do not publish it to GitHub.
3. Merge this isolated ASR change into asr/pilot-foundation after review; coordinate
   team integration separately. Main is not modified by this change.
4. Connect the existing NLU/Resolver and Verifier/Policy when their artifacts are ready;
   test missing arguments, negation, ambiguity, no-action and out-of-scope cases.
5. Reconcile the original research comparison matrix (including lambda/seeds),
   freeze the complete system, then run untouched final evaluation. Repeated
   development selection is not independent final-test evidence.
