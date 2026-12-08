# Current execution priority — 30 October 2026

Use [ASR execution roadmap](../ASR_EXECUTION_ROADMAP_20261030.md) for current sequencing, active inputs and cleanup status. Earlier next-action statements below are historical. Desktop test synthesis is deferred and is not a training prerequisite. No main mixed-source training or benchmark gain is claimed.

# Barbod: current implementation checkpoint

Date: 2026-10-28. This is a current evidence supplement to Master Handoff 2.0.0 section 34, not a replacement architecture.

- Lead: ASR adaptation, weighted objective, audio augmentation, acoustic evaluation; shared app/integration responsibility remains.
- Local user-reported evidence: Python 3.11.9 and pip 24.0 run from project .venv. VS Code project is open. Windows tests and smoke are now supported by user-supplied terminal output (see below).
- Repository: shared private GitHub repository. Source remains in Git; raw data/models/run outputs remain in Drive. Personal account/storage identifiers stay out of this shared record.
- Implemented in this task: bounded AudioRecord inspection, existing-ASRResult adapter, evidence sidecar, critical-offset mask reference, no-model smoke, optional local-model baseline entrypoint, tests and starting config.
- Verified in authoring environment: eight unittest cases and model-free smoke. Existing three contract fixture functions pass by direct invocation. Real weights/GPU/LoRA/export checks have NOT run. Windows offline tests/smoke are recorded below.
- Current next action: review the integrated Desktop text draft, then pin and test synthesis. SLURP masks and the train fit/reserve split are saved; remaining development partitions, other sources and full training are pending.
- Current verified technical gate: two fixed-fixture optimizer updates, adapter reload/merge, CT2 conversion and single-fixture GPU inference. No full project training run or benchmark result exists from this step.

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

Structured summary: research/results/asr/pilots/2026-10-28-turbo/summary.json. This supplement supersedes the older pending Colab checks only where evidence is explicitly stated.

## Notebook archive checkpoint — 28 October 2026

The original 22-cell Colab notebook was fetched and inspected after its direct URL was supplied; its executed bytes are preserved unchanged in the personal backup. A source-only notebook is now stored at research/notebooks/asr/Barbod_ASR_Turbo_Pilot_01.ipynb. It strips runtime outputs, widget/audio data and Colab-specific metadata.

The original saved session lacks the Path import and PROJECT_ROOT definition, although its old kernel held those values. The derived source adds them, pins the observed model/audio revisions, checks the approved audio SHA256, retains the reviewed pilot text, guards the optional torchao repair, and labels the processed EOS flag correctly. This resolves a reproducibility defect without editing the live notebook remotely.

Validation: JSON structure and syntax compilation of all Python cells passed after substituting IPython shell commands for syntax checking. Original outputs were inspected as an experiment log, not treated as a fresh-kernel execution. Fresh-GPU top-to-bottom execution, nbformat validation and notebook visual-render inspection were not performed in the authoring environment. These gaps are recorded in research/results/asr/pilots/2026-10-28-turbo/notebook_audit.json.

The active user should add the missing path definitions to the top of the live notebook and save it; do not Run all or reset the current runtime as part of that small fix. Existing pilot weights and optimizer state remain the one-update checkpoint. Actual resumed training/export is still pending.

## Continued-update checkpoint — 28 October 2026

The resumed-step report was read from shared storage. A second AdamW update completed using the restored model/optimizer/scaler: counter 2, 80 LoRA A tensors with nonzero gradients and 160 changed adapter tensors. Loss before that update was 0.3304056227207184 on the same reviewed public fixture (lambda zero), not a benchmark or evidence of generalization. The step-2 adapter/config/optimizer state/report were independently copied to personal backup storage. This supersedes the older 'continuation pending' status for this same-runtime single-sample check only.

A new runtime replay, uninterrupted-versus-resumed trajectory comparison, merge/export validation, dataset-family audit and command-weighted real training remain pending. Structured evidence: research/results/asr/pilots/2026-10-28-turbo/resumed_step2.json. Next: compare adapter and merged-base outputs before saving an export candidate.

## Export and recovery checkpoint — 28 October 2026

This current section supersedes the older pending statuses above where explicitly stated. Adapter and merged-base transcripts matched on the same fixture; FP16 logits differed (maximum 0.0625, mean 0.0097053461), so numerical equivalence is not claimed. After a real Runtime loss, Barbod reloaded the pinned base and step-2 adapter, verified all 160 adapter tensors against saved weights, and merged without repeating optimizer updates.

The saved Drive reports confirm CTranslate2 4.8.4 FP16 conversion and GPU generation matching the reviewed public-fixture reference. First generation took 1.521837895 seconds; this is not an app latency or performance benchmark. CUDA 12 cuBLAS 12.9.2.10 and cuDNN 9.27.0.42 were installed in an isolated folder and selected before starting a child Python process, leaving Colab PyTorch unchanged. Transformers 5's nested feature-extractor config was exported as a standalone compatibility file.

Barbod's Colab output confirms both project and personal copies of export ct2-fp16-199108d9 passed size/SHA-256 checks. Small evidence reports are stored alongside the model; large weights stay outside Git.

The newly saved 37-cell notebook was fetched; its executed bytes were copied privately to personal backup. A source-only historical Session_Log preserves all later cells without outputs or runtime metadata. It is explicitly not a Run-All recipe because it spans multiple runtime states. The original Pilot_01 source remains the earlier training walkthrough.

Use research/notebooks/asr/Barbod_ASR_Turbo_Recovery_02.ipynb after Runtime loss. It defines its own paths, copies and verifies the existing export, prepares isolated CUDA libraries, recreates the pinned audio features and runs inference in a child process. It performs no optimizer step, PEFT load, merge or conversion. New recovery reports are written to both run and personal backup folders with unique names. It is export recovery, not training-state recovery.

Validation completed locally: notebook JSON/basic structure, compilation of all six Python cells and the child script, valid-manifest acceptance, same-size corruption rejection and traversal rejection. Fresh Colab GPU execution, formal nbformat validation and notebook-viewer inspection remain pending; see recovery_notebook_audit.json. Do not call this new notebook fully replay-validated until those Colab outputs are reviewed.

## SLURP preparation and next-session control — 28 October 2026

The recovery notebook's sections 1–6 completed in user Colab and two uploaded recovery reports were byte-identical. Dataset preparation then continued in that same saved notebook; its executed copy is backed up privately and all 40 cells are preserved in a source-only historical session log. The new Control_04 notebook restores inputs independently of that historical kernel.

Source SLURP revision: 8eb16545762be97ace75334109d73824217311f1. Original annotations and their checksums are copied to project and personal storage. The candidate audit found one filename with two conflicting references, 85 metadata groups spanning original splits, and 77 train rows connected transitively to devel/test. The retained candidate list has 50,310 references; 316 holdout-linked references plus 2 conflicting references were excluded without changing originals. Original devel/test independence is still unresolved for 11 connected groups; no speaker-disjoint claim is made.

Barbod's complete decoder output reports 72,395 valid mono 16-kHz FLACs, no failed/empty/over-30-second files and zero missing candidate files. Decoded PCM audit found zero exact duplicate groups and zero candidate matches to held-out PCM. The source archive (Zenodo 4274930) passed its published MD5 and SHA-256 checks, and both Drive copies passed SHA-256. Near-duplicate audio is not claimed absent.

All retained source statuses are correct; positive source WER is not used as an automatic label-rejection rule because SLURP's WER fields score prior ASR hypotheses against references. Labels for 11,435 distinct references were encoded without truncation; maximum length 44, decoder limit 448. A real two-example CPU feature/target batch passed finite values, EOS retention and padding masking; optimizer updates remain zero for this data-preparation stage.

The saved preparation metadata and manifest were read directly from Drive. Preparation ID: slurp-lambda0-prep-20261028T180632Z-8e75c662. Manifest SHA-256: a656144aa71a1b667539a1edb5802169baf492501256603a91cef7e1b316a2bf. The new runner pins that identity and restores candidate audio from the backed-up archive after runtime loss.

Next: run Control_04 sections 1–4 and inspect the GPU preflight report. A separate gated cell starts a bounded 20-update SLURP-only lambda-zero control; it is not full mixed-source training. The source is compiled and offline integrity/archive tests pass, but its new GPU preflight, training and checkpoint-resume paths remain unexecuted. See docs/ASR_CONTROL_START.md for exact scope, parameters, storage and shutdown steps.

## Real-data control completed — 29 October 2026

Run slurp-control-20261029T135247Z-29be7d82 completed 20 optimizer updates over 320 unique scheduled SLURP candidate references, seed 17, lambda 0, effective batch 16. The completion record, all 20 sequential progress entries and run_config were read directly from Drive. Source runner SHA-256: a108ebd82a6aff3561ab84b401c85d0eabab5c7ba5348866833f1175b12355a0. Fresh pinned-base LoRA initialization was used, not the prior public-fixture pilot adapter.

The user-reported real-batch GPU preflight had finite loss 1.5235241652, zero missing/nonfinite gradients, 80 nonzero-gradient tensors, unchanged adapter weights, zero optimizer updates and peak allocated GPU memory 1.9908533096 GiB on T4. Reports were saved in both storage locations. Checkpoints 0/5/10/15/20 exist in the project run; the Colab output reports each project/personal copy passed its hash verification. Final checkpoint: step-0020-34ee9d99.

Loss entries use different training batches; their fluctuations and final value 1.6662595123 do not establish accuracy changes or a validation trend. No benchmark, weighted-critical training, main-study mixed-source run or independent evaluation has been performed. The new interrupted-resume code path has not been exercised. Structured evidence is under research/results/asr/controls/2026-10-29-slurp-lambda0/.

## Critical span draft and token alignment — 29 October 2026

The uploaded executed Critical_Spans_05 notebook was inspected: 12 code cells, no saved error outputs, SHA-256 d1d2c2339494fe735a73ec1c4bc5ab5468a75fcf87282562873f3d3f657bcd93. A source-only historical copy is committed; its original execution remains in the uploaded notebook. Immutable snapshot writes and interactive module upload mean this log is not a Run-All recipe.

Exact source-token alignment passed for 11,282 retained references. Length-preserving character-wise casing recovery added 110, leaving 43 annotation/text mismatches requiring entity review. No reference text was rewritten. Entity output and a combined critical draft were saved and hash-checked in both Drive locations, per saved notebook outputs.

The reviewed lexical-negation policy produced 123 explicit cue spans across 121 rows; 10 cue occurrences remain covered by entity spans and 4 were not labelled as negation. This marks lexical cues, not command scope or permission. Source-conditioned action rules produced 5,467 proposal spans across 4,937 rows; 5,878 rows had no explicit cue found and 577 had no rule. These action annotations remain heuristic proposals, not human gold.

The combined draft mapped to 11,392 target-token mask rows with 29,677 critical tokens. Every character span mapped, saved labels stayed identical, and special/control/EOS critical masks were zero. There are 2,147 zero-critical rows; they retain ordinary loss weights. The checked CPU batch had lambda-0 weights 1 and lambda-3 weights 1/4 on valid labels, EOS loss weight 1 and padding weight 0. Optimizer updates in this phase: zero. Token-mask arrays still need their own Drive snapshot; action-proposal quality review remains incomplete. Weighted training has not started. Structured evidence: research/results/asr/data/2026-10-29-critical-spans/token_mask_checkpoint.json.


## Frozen SLURP partition and Desktop draft — 29 October 2026

The latest uploaded Critical_Spans_05 notebook has 19 code cells and no saved error outputs. Its source-only session log is updated without treating it as a fresh-kernel Run-All recipe. Saved outputs report version-2 masks with 29,657 critical tokens and the matched view with 50,207 audio references / 11,391 reference rows. The 43 unresolved entity rows and action row 4571 remain excluded from this matched comparison pool; zero-mask rows remain included.

Frozen split slurp-fit-reserve-v1-20261029T151926Z-b5c87b66 assigns 40,181 audio references to upstream fit and 10,026 to verifier reserve. All 60 canonical classes occur in both; reported family/row/sample overlap is zero. Deterministic family allocation targets 20% audio references per class; cooking_query has four families and an indivisible 1/3 family split. Project and personal copies passed SHA-256 checks in the uploaded outputs. This is saved-session evidence, not a new direct inspection of every Drive artifact.

The earlier 20-step control used the pool before this reserve freeze. Do not initialize a main producer from that checkpoint. Use the pinned fresh base and new adapter, train only on upstream-fit, and regenerate reserve predictions after freezing each producer.

Desktop_Text_Draft_06 is a self-contained CPU-only two-cell notebook: 240 fictional goal/state/text records across six proposed partitions and eight contract intents, a deterministic 200-item review queue, schema checks, exact slot offsets, referenced-object checks and versioned verified dual copies. It is a small text pilot, not the full 12,000-request dataset. Runtime inputs exclude hidden original goals and expected proposals. It does not generate audio, mark action/negation spans, freeze semantic template independence, or start training. Non-test Kokoro and final-test MeloTTS revisions/voices still need pinning. Review and expansion gates are explicit in plan.json. See research/results/asr/data/desktop_draft_06_validation.json for actual local execution evidence and remaining Colab/viewer gaps.


## Desktop draft Colab save and synthesis pilot preparation — 29 October 2026

Barbod's Colab output reports desktop-text-draft-v1-acd9cc46e876 saved and SHA-256 verified in both project/personal locations: 240 records, schema valid, zero exact-text overlap or shared literal template skeletons. This does not certify semantic independence or training readiness.

Code review identified a potential destination collision in the duplicate-basename setup and an underspecified search relevance label for report/reports distractors. Desktop_Review_TTS_07 preserves v1 and writes a corrected v2 draft. Locally executed revision cell passed schema, partition, original preservation, queue balance and idempotent-copy checks: 18 ambiguity workspace corrections, 6 search relevance corrections and 48 polite-text rewrites. Human-gold flags stay false.

The new three-cell Colab notebook also prepares an isolated TTS venv and eight upstream-fit-only CPU diagnostic clips, with Kokoro 0.9.4, pinned v1.0 model revision f3ff3571791e39611d31c381e3a41a3af07b4987, af_heart, speed 1, recorded model/voice SHA-256, 24-kHz originals and 16-kHz resampled copies. No final-test text is synthesized with Kokoro. Model and voice metadata were checked against the official pinned repository. The isolated dependency installation, actual model synthesis and listening review have NOT run in the authoring environment; these are the next Colab checks. All 31 local ASR unit tests pass. Numerical waveform QC must not be treated as transcript fidelity or the required later 200-sample review.


## Desktop synthesis passed; full-size text candidate prepared — 29 October 2026

User-reported evidence confirms Python 3.13 TTS installation/import and phonemizer checks after replacing the incompatible PyPI distributions with official source pins: Kokoro dfb907a02bba8152ca444717ca5d78747ccb4bec and Misaki fba1236595f2d2bf21d414ba6e57d25256afada3. Parent Torch remains 2.11.0+cu130; Transformers 4.57.6 lives in the isolated venv. Colab ensurepip is bypassed using parent pip with --python. The source-reference notebook is corrected; Barbod actually continues by appending cells in notebook 06, with English-only code/comments.

Environment desktop-tts-source-environment-e73e9ecbeda8 and pilot desktop-kokoro-pilot-9096f6de38f7 passed dual-copy hash checks per user output. Eight CPU upstream-fit-only clips, one per intent, passed numerical QC. Barbod explicitly confirmed all eight sounded correct. Listening receipt listening-review-4d2e77a2a8c5 is saved under both pilot copies. No final-test audio was synthesized and this is not the required 200-sample review.

scripts/asr/build_desktop_candidates.py is an appended-cell recipe, not a new notebook. Local execution on reconstructed v2 prototypes generated 12,000 unique text requests with planned 6000/2000/1000/500/500/2000 partition counts and per-partition class counts differing by at most one. It adds fictional content identities, latent goals and explicit clarification responses; missing app wording without slots is used only once per partition to prevent artificial duplicate texts. The candidate has 132 actual template strings, not 12,000 independent linguistic templates. Declared family assignments and exact text checks do not certify semantic family independence. Argument spans are retained but complete checked action/negation coverage remains pending. A deterministic scenario-aware 200-record review queue is selected before synthesis. Candidate size is approximately 45 MiB per copy. All six subsets remain text-only; no training-ready or frozen-main-dataset claim is made. Actual Colab candidate execution remains pending.


## Full candidate audit and critical masks prepared — 29 October 2026

The user completed candidate desktop-12000-text-candidate-a2c2f1e4f6c0 and both copies passed their Colab hash checks. Its actual project Drive manifest was read: SHA-256 a2c2f1e4f6c05c152d3603a3a044f4ae51b9638095199795a456b161178e5476. All six locally reconstructed partition files match those recorded SHA-256 values exactly, enabling inspection without inferring unseen file contents.

Adversarial review identified two limitations requiring correction before a main freeze: one near-template pair between reserve/policy missing-destination copy requests, and structurally isomorphic folder layouts hidden by different path names. The new annotation helper edits 12 policy references and assigns 24 non-isomorphic rooted folder-tree families before instantiation, four per partition. Every partition uses both seven- and eight-folder layouts; size alone is not held out. Local verification of all 12,000 actual graphs found zero cross-partition unlabelled tree overlap, and destination aliases/clarification paths remain consistent. Original snapshots are preserved.

Versioned rule-based spans now cover argument slots plus authored literal action/lexical negation cues. Local tests used the actual saved processor tokenizer.json, independently fetched and checked against SHA-256 ade31527a978dfad3d929ed13091b97f672c7349bdbd0b42c44fb8b31502ae16. All 12,000 token-mask rows passed: 147,179 critical target tokens, maximum label length 41, no truncation, zero special/EOS critical masks, EOS loss weight one and padding weight zero. Deliberately unmappable spans are rejected. This is lexical rule supervision, not human gold, a command-scope classifier, or proof of universal semantic family independence. The new helper's full WhisperProcessor wrapper execution and dual-copy publication still need the next Colab cell. No new audio, training or benchmark results are inferred.


## Completed annotation checkpoint and session recovery — 29 October 2026

The saved executed Desktop_06 upload was inspected: 11 cells, 8 code cells, zero saved error outputs, SHA-256 98d1e588443008a2188635d0e15c5cfaace989cad37fa8970fdfd592ad59c9e0. It confirms the full WhisperProcessor-based annotation cell completed in Colab and both copies of desktop-critical-candidate-c442a262d54f passed verification. The actual project Drive manifest was independently read: c442a262d54f1916ad67755d6d2fe0ee56612a9c56ecfa4cb6e4d6837ed08b3a, 14 files. Saved outputs confirm 12,000 mask rows, 147,179 critical targets, maximum 41 labels, mapped spans, retained EOS and correct special/padding masks; 24 actual layout families, four per partition, zero unlabelled tree overlap. No audio has been generated for these full-size texts; rule annotations remain non-gold and the main study is not training-ready.

A source-only historical Session_Log preserves the uploaded cells. It is not a Run-All recipe because the successful TTS setup relies on a venv initialized during an earlier failed kernel attempt. The original Pilot/Text_Draft source is retained. New recover_desktop_session.py is an independently defined recovery entrypoint: it checks both current snapshots against the pinned manifest, restores trusted stdlib helpers and review IDs, reports current package versions and whether a surviving old TTS venv passes import/source-pin probes. It generates no text/audio and performs no training. Its checksum verifier rejects same-size corruption locally; full fresh-runtime Colab execution remains pending. Resume in the same notebook 06 by appending a recovery cell; do not replay historical cells.


## Recovery passed and synthesis conditions assigned — 29 October 2026

User Colab output confirms recovery receipt desktop-session-recovery-266ff2c3b339: both checkpoint copies (14 files each) passed the pinned manifest checks; no preparation rerun or audio generation occurred. Parent Python is 3.13.16, Torch 2.11.0+cu130, Transformers 5.20.2, PEFT 0.21.2 and Accelerate 1.15.0. The old temporary TTS venv no longer exists. The fixed review queue contains 166 non-test requests and 34 test requests.

prepare_desktop_synthesis.py saves a provisional producer plan before synthesis and rebuilds the previously working isolated Kokoro environment using the official pinned source commits. It assigns ten actual US-English Kokoro voices as five disjoint pairs. Voice metadata/SHA-256 values are read from pinned model revision f3ff3571791e39611d31c381e3a41a3af07b4987. Within each partition and class, voice counts differ by at most one, and the preselected review IDs remain unchanged. The final test uses original MeloTTS-English revision bb4fb7346d566d277ba8c8c7dbfdf6786139b8ef with only EN-US/EN-BR/EN_INDIA/EN-AU, exactly 500 planned requests each. The pinned config reports 44,100 Hz and a fifth EN-Default speaker that is deliberately unused. Melo source commit is 209145371cff8fc3bd60d7be902ea69cbdb7965a; its runtime remains unverified and separate from Kokoro/ASR.

Local assignment tests passed against a reconstructed review queue whose bytes match the actual saved queue SHA-256: 12,000 unique mappings, 166 Kokoro/34 Melo review items, balanced per-class/partition voices and 500 items per final style. The new runtime rebuild and all 200 synthesis/listening checks remain pending. This plan is not permission to train or publish benchmark results, and no semantic-family certification is inferred from these allocation tests. Installer failures preserve logs in both locations; no parent Python package upgrade is intended.


## Kokoro restored; resumable review generation ready — 29 October 2026

Barbod reports successful isolated environment desktop-kokoro-environment-1ac62b950cfe and synthesis plan desktop-synthesis-plan-9a2678bbfe3ad9be-aa62c180, each copied and SHA-256 verified twice. CUDA is available; parent versions are unchanged. The actual plan manifest was read from project Drive: 19d1b5b2cbfb7b4c8be1839caba165d1b9a221ff3819486aa2e61d73214d171a. Both main and review voice counts match the planned allocation. Audio generation for the cohort has not yet been reported.

The new generate_kokoro_review.py executes only the 166 preselected non-test Kokoro rows. It verifies pinned weights/ten voice packs, resets RNG per request and uses float32 on CUDA when available, otherwise CPU. The producer identity records hardware, software, plan and worker code; a different producer gets a different output root. Native 24-kHz and resampled 16-kHz FLOAT WAVs, per-member hashes, phonemes and numerical QC are stored in ZIP batches of eight, then copied/verified to both locations. A runtime interruption can require regenerating at most the uncommitted batch. Valid saved batches are reused, a missing peer is repaired from its verified copy, and incomplete staging copies are preserved. Conflicts/corruption fail instead of overwriting final data. Source seeds do not constitute a claim of bitwise equivalence across different hardware.

Storage/queue tests pass: all 34 ASR unit tests, wrong-assignment/corruption rejection, interrupted staging recovery and rejection of a final-test row inserted into the Kokoro queue. Actual GPU inference and the full 166-clip run remain the next Colab check. Numerical pass flags do not establish spoken reference fidelity; human review and 34 Melo clips are still pending. No full 12,000-clip generation, training or benchmark is authorized by this helper's completion status.

