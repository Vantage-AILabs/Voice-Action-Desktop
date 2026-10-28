# Barbod: current implementation checkpoint

Date: 2026-10-28. This is a current evidence supplement to Master Handoff 2.0.0 section 34, not a replacement architecture.

- Lead: ASR adaptation, weighted objective, audio augmentation, acoustic evaluation; shared app/integration responsibility remains.
- Local user-reported evidence: Python 3.11.9 and pip 24.0 run from project .venv. VS Code project is open. Windows tests and smoke are now supported by user-supplied terminal output (see below).
- Repository: shared private GitHub repository. Source remains in Git; raw data/models/run outputs remain in Drive. Personal account/storage identifiers stay out of this shared record.
- Implemented in this task: bounded AudioRecord inspection, existing-ASRResult adapter, evidence sidecar, critical-offset mask reference, no-model smoke, optional local-model baseline entrypoint, tests and starting config.
- Verified in authoring environment: eight unittest cases and model-free smoke. Existing three contract fixture functions pass by direct invocation. Real weights/GPU/LoRA/export checks have NOT run. Windows offline tests/smoke are recorded below.
- Current next action: verify a continued update/export and fresh-runtime replay of the archived notebook source; see the Colab checkpoints below.
- Next dependency: actual Colab/processor/data pilot and shared evidence-contract review. No full training run or benchmark result exists from this step.

Storage rule: one run ID per output directory, preserve failures, never overwrite raw data or another run. Commit only small source/config/tests. A Git backup does not capture ignored data; copy selected completed run folders to versioned Drive locations.

Schedule: report target remains 27 November 2026 with 28-29 November buffer. Exact instructor submission time is unconfirmed. The past 23 October milestone is not retroactively marked complete; the 30 October data/baseline milestone is still unverified.

## Windows validation checkpoint — 28 October 2026

Evidence source: Barbod's terminal output pasted into the project conversation; not remote inspection of his machine.

- Eight ASR unittest cases passed in 0.069 seconds on Python 3.11.9.
- Smoke run: asr-20261028T120022Z-94aee1ed.
- Code commit: b1ee5a9b34934f2c68368eecd40c20cf3a4da5ff.
- run.json status: completed; is_training: false.
- entrypoint_sha256: 66ea79e4888c90201c9f3bdbaf140f0c1590246483feb82dbf398954c0e5cc5a.
- contracts_sha256: 42e3c000ccc17cda865fce214754385fc70d22e07c988f31bc12bc478954a8bc.
- CLI reported kind: mock_fixture_not_model_output. The actual result.json bytes have not been fetched from Windows or independently archived.
- This completes the Windows offline interface gate only. Next: inspect actual Colab accelerator/Python, then prepare the tiny real Turbo pilot. No real ASR or training metrics are inferred.

## Colab pilot checkpoint — 28 October 2026

The small run reports were read directly from shared storage. Base revision: 41f01f3fe87f28c78e2fbf8b568835947dd65ed9. Python 3.13.16, torch 2.11.0+cu130, transformers 5.20.2, peft 0.21.2, accelerate 1.15.0; Tesla T4. Removed incompatible optional torchao 0.10.0 without changing PyTorch/CUDA.

Turbo loaded in float16. Rank-8, alpha-16, dropout-0.05 LoRA targeted 80 q/v projections with 1,638,400 trainable float32 parameters. The reviewed public audio fixture was used only for a technical single-sample pilot, not project training/benchmarking. One AdamW update at LR 1e-4, weight decay 0, lambda 0 completed; 80 adapter tensors changed.

Drive reports confirm 160 saved/reloaded adapter tensors, zero maximum logit difference in a teacher-forced eval comparison, 160 optimizer states restored, and matching Scaler/Torch/CUDA RNG states. Actual continuation after restoration and fresh-runtime recovery are not yet tested. The single initial inference time is not local app p95 or a benchmark result. Whisper's returned sequences remove EOS in the inspected Transformers version, so a missing last EOS in that returned tensor is not a validated truncation detector.

A separate personal copy of the adapter, optimizer state and small run records has been created. Original notebook source was not found under the expected name in the connected account, so source archival is pending its actual URL. Do not run full training or claim export/quantization/weighted-command gains from these checks.

Structured summary: results/asr/pilots/2026-10-28-turbo/summary.json. This supplement supersedes the older pending Colab checks only where evidence is explicitly stated.

## Notebook archive checkpoint — 28 October 2026

The original 22-cell Colab notebook was fetched and inspected after its direct URL was supplied; its executed bytes are preserved unchanged in the personal backup. A source-only notebook is now stored at notebooks/asr/Barbod_ASR_Turbo_Pilot_01.ipynb. It strips runtime outputs, widget/audio data and Colab-specific metadata.

The original saved session lacks the Path import and PROJECT_ROOT definition, although its old kernel held those values. The derived source adds them, pins the observed model/audio revisions, checks the approved audio SHA256, retains the reviewed pilot text, guards the optional torchao repair, and labels the processed EOS flag correctly. This resolves a reproducibility defect without editing the live notebook remotely.

Validation: JSON structure and syntax compilation of all Python cells passed after substituting IPython shell commands for syntax checking. Original outputs were inspected as an experiment log, not treated as a fresh-kernel execution. Fresh-GPU top-to-bottom execution, nbformat validation and notebook visual-render inspection were not performed in the authoring environment. These gaps are recorded in results/asr/pilots/2026-10-28-turbo/notebook_audit.json.

The active user should add the missing path definitions to the top of the live notebook and save it; do not Run all or reset the current runtime as part of that small fix. Existing pilot weights and optimizer state remain the one-update checkpoint. Actual resumed training/export is still pending.

## Continued-update checkpoint — 28 October 2026

The resumed-step report was read from shared storage. A second AdamW update completed using the restored model/optimizer/scaler: counter 2, 80 LoRA A tensors with nonzero gradients and 160 changed adapter tensors. Loss before that update was 0.3304056227207184 on the same reviewed public fixture (lambda zero), not a benchmark or evidence of generalization. The step-2 adapter/config/optimizer state/report were independently copied to personal backup storage. This supersedes the older 'continuation pending' status for this same-runtime single-sample check only.

A new runtime replay, uninterrupted-versus-resumed trajectory comparison, merge/export validation, dataset-family audit and command-weighted real training remain pending. Structured evidence: results/asr/pilots/2026-10-28-turbo/resumed_step2.json. Next: compare adapter and merged-base outputs before saving an export candidate.
