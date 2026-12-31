# Unified NLU Runtime v1 — Qwen 4B QLoRA + DistilBERT T36 + Entity Resolver

**Purpose:** one text-to-structured-draft interface, never a desktop executor.

> **Scope:** This guide describes the historical research runtime and its `primary_fallback` mode, not the current Windows Desktop model-selection policy. The Desktop Assistant uses a selected NLU mode without automatic cross-model fallback. Although `qwen_only` is the daily-mode normalization default, the current packaged Desktop initializes missing model preferences to `distilbert_only`.
>
> In either `qwen_only` or `distilbert_only`, if the selected backend is unavailable or cannot produce a valid parser/resolver result, the NLU runtime fails closed with `next_step: nlu_unavailable`, `action_proposal: null`, `execution_authorized: false`, and `fallback_used: false`. Valid `NO_ACTION` and `OOS` results are not backend failures.
>
> The `compare_no_execute` mode is observational only. It records available backend results without selecting a top-level action proposal and returns `next_step: comparison_only_no_execution`. It cannot authorize execution. See the [current Desktop quick start](../../README.md#quick-start) and [daily-mode implementation](../../src/nlu/unified_runtime.py).

- Primary: `Qwen/Qwen3-4B-Instruct-2507` plus the released QLoRA adapter, 4-bit NF4 (CUDA GPU).
- Fallback: portable selected T36-B DistilBERT + WordPiece Viterbi, default CPU.
- Fallback only on parser absence, exception, invalid JSON/schema or rejected resolver input. Do **not** compare raw confidences between models. Valid `NO_ACTION` and `OOS` must be respected, not overridden.
- Both models use the same eight intents and five slot roles in `configs/nlu/schema.json`; normalization preserves exact values in the transcript, checks DistilBERT offsets and strips only extra offset fields.
- Entity Resolver is the existing allowlisted demo registry (`demo://` paths). Approximate auto-accept is disabled. `execution_authorized` is **always false**.
- `CREATE_FOLDER` may have optional `DESTINATION`. With destination missing, a structurally complete proposal requires explicit approved workspace-location policy **or** a user question/confirmation; never pick an arbitrary folder. Move, copy, rename need explicit verifier/preview/confirmation. **A complete ActionProposal is not permission to execute.**
- `next_step` is a routing hint for Mansoureh's verifier/policy and never an executable shell command.

## Source artifacts and locations

- Qwen QLoRA ZIP (14.9 MB, includes adapter and tokenizer): `models/nlu/qwen3_4b_qlora/qwen4b_lora_adapter_release.zip` in Git; identical release remains in Google Drive `02-experiments/nlu/qwen/qwen3_4b_qlora_rank8_seed17/`.
- T36-B portable release ZIP (~245 MB, **not** in Git): [T36 Google Drive folder](https://drive.google.com/drive/folders/10KTBK3e75t_sxlGaebb1Ny7TqkEtMxIo), filename `T36_B_Viterbi_Model_Release.zip`.
- Runtime modules: `src/nlu/unified_runtime.py`, `src/nlu/model_backends.py`.
- Safe command-line demo: `scripts/smoke_unified_nlu.py` (read-only parser; no real filesystem actions).

## Installation and execution

Run from the **repository root** in a Python 3.10+ virtual environment. `torch`, `transformers`, `peft`, `accelerate`, `bitsandbytes`, `safetensors`, `numpy`, `rapidfuzz`, and `jsonschema` are needed for the combined GPU backend. T36 helper was originally produced using `transformers==4.51.3`; Qwen training used later Transformers/PEFT. In a shared environment, **test both models together**; if they are incompatible, keep the two backends in separate subprocesses/environments with the same output contract. Do not silently downgrade or retrain the weights.

Extract both ZIPs in separate private local folders **without overwriting** their original archives. Example:

```bash
python -m zipfile -e models/nlu/qwen3_4b_qlora/qwen4b_lora_adapter_release.zip local_model_releases/qwen_adapter
python -m zipfile -e /path/to/T36_B_Viterbi_Model_Release.zip local_model_releases/t36
```

On CUDA, both backends:

```bash
python -m scripts.smoke_unified_nlu --text "Open Chrome" --request-id demo1 --qwen-adapter-dir local_model_releases/qwen_adapter --t36-release-dir local_model_releases/t36
```

On CPU, use T36 only:

```bash
python -m scripts.smoke_unified_nlu --text "Open Chrome" --request-id demo2 --t36-release-dir local_model_releases/t36
```

**Important:** `--qwen-adapter-dir` must point to the **extracted folder** containing `adapter_config.json`, not to the ZIP. T36 directory must contain `portable_inference.py` and `model/model.pt`. The base Qwen model is downloaded by Hugging Face on first load and requires appropriate disk/GPU memory; no private Drive credentials are embedded in code. Do not commit extracted checkpoints, caches or a real Windows registry.

Test logic with no GPU or pretrained weights:

```bash
python -m unittest discover -s tests/integration -p 'test_unified_nlu_runtime.py' -v
python -m unittest discover -s tests/resolver -p 'test_er_runtime_contract.py' -v
```

## Release limits and test claims

The 100% Qwen QLoRA joint exact score is for **200 reused synthetic model-selection examples**, not an independent real-world evaluation. The T36 model-selection and diagnostics are also synthetic. This integration unit test uses mocked model outputs; it **does not prove** Qwen/T36 inference, Whisper transcription, verifier calibration, Windows registry enumeration or real-world command safety. These are separately gated integration tasks.
