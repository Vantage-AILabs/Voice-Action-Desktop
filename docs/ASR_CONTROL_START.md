# Start the short SLURP control after runtime loss

Use `research/notebooks/asr/Barbod_ASR_SLURP_Control_04.ipynb` in Colab with a GPU.
It embeds `src/asr/slurp_control.py` and needs no GitHub credential. Do not Run All
on the historical Data_Preparation_03 session log.

Tonight, execute sections 1–4 in order: mount Drive, verify prepared inputs,
check dependencies, and execute real-batch forward/backward without an optimizer
update. Save the notebook and retain the two saved preflight-report paths.
The new GPU preflight has not yet been executed when this source was committed.

After a runtime reset, execute sections 1–5 again. Source audio is restored from
the verified Drive archive and extracted locally; a new Zenodo download is not
needed. Section 6 defaults to `START_TRAINING = False`. Set it to true when ready
to start the explicitly requested short run. There is no training side effect in
sections 1–5.

## Scope

This is a 20-update, clean SLURP-only lambda-zero control on 320 deterministically
sampled retained recordings. It does not run the mixed-source 1,500-update study,
desktop adaptation, critical-weighted training, calibration or evaluation.
No accuracy/latency improvement can be inferred from its training loss.

| Setting | Short control |
| --- | --- |
| Base | whisper-large-v3-turbo, revision 41f01f3fe87f28c78e2fbf8b568835947dd65ed9 |
| Initialization | fresh base and fresh seed-17 LoRA; earlier pilot adapter excluded |
| LoRA | rank 8, alpha 16, dropout 0.05, encoder/decoder q/v projections |
| Precision | FP16 autocast, FP32 adapters, GradScaler |
| Batch | microbatch 2, accumulation 8, effective batch 16 |
| Loss | per-example normalized cross-entropy, then example mean; lambda 0 |
| Optimizer | AdamW, LR 1e-4, weight decay 0, constant LR, grad norm cap 1 |
| Duration | 20 optimizer updates; no evaluation or augmentation |
| Checkpoints | updates 0, 5, 10, 15, 20; both Drive locations hash-verified |

These settings define a bounded initial control, not final main-study settings.

## Saved inputs

Preparation ID: `slurp-lambda0-prep-20261028T180632Z-8e75c662`.
It is under `01-datasets/processed/v001/` in the shared project and mirrored
under `datasets/processed/v001/` in personal backups. Its exact manifest SHA-256
is pinned by the runner. The prepared files include 50,310 candidate references,
11,435 label rows, the saved processor, and the checked two-example batch.

The real-audio archive is under `01-datasets/raw/v001/slurp-audio-4274930/`.
SHA-256: `7f8fdd5e58960d22d2d0557612a407dd57bfa6188776f2d4fd47926a68b18dd5`.
Both source archive copies were verified by Barbod's Colab output. The source
annotations remain unchanged. Candidate filtering removes 316 references linked
to official devel/test groups and 2 references with conflicting text for one
filename. Eleven connected groups still involve both original devel and test;
independent project evaluation partitions remain unresolved. Speaker-disjoint
evaluation is not claimed. Exact PCM overlap with retained candidates was zero;
near-duplicate acoustic content was not tested.

## Checkpoint recovery

Save the printed project run folder. If training is interrupted, open a fresh
runtime, run sections 1–5 and place that exact path in `RESUME_RUN` in section 6.
The runner validates the package/config/source identities and restores the latest
complete checkpoint's adapter, optimizer, scaler, RNG and deterministic cursor.
It ignores `.incomplete` folders and never overwrites a completed checkpoint.
Recent updates after the last complete checkpoint can be lost. Progress entries
include attempt IDs so replayed updates can be distinguished.

The new runner's GPU training and interrupted-resume paths are not yet executed.
Offline tests cover package corruption/path rejection and bounded archive restore.
Do not claim numerical replay equivalence before an actual interruption test.

## End the session

Save the Colab notebook with Ctrl+S and wait for save completion. Confirm the
preflight reports were written to both locations. After that, disconnect the
runtime and shut down the laptop. `/content` and RAM are disposable: restore them
from Drive on the next session. Source code and small progress records are in Git;
large data/model artifacts remain in Drive.
