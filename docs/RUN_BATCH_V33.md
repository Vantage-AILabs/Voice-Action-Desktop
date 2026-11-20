# Run the real V3.3 text/ASR batch (research only)

**Canonical branch:** `integration/desktop-e2e-v1`. This workflow **does not execute Windows commands** and the example inventory is **synthetic**. Calibration is **not validated for deployment**; Q-values are not measured accuracy or permission to execute.

## What is exercised

- One real Qwen3-4B-Instruct-2507 NF4 base + QLoRA adapter load.
- One real V3.1 role-blend Verifier base + Task Head overlay load, with SHA verification.
- Each example follows `DesktopDryRun` → `UnifiedNLURuntime` → `Resolver` → `Verifier` → `Decision`; V3.3 adds independent guard diagnostics.
- Eight *hand-authored smoke cases*, not an independent test set: OPEN_APP, COPY_FILE, MOVE_FILE, CREATE_FOLDER, RENAME_FILE, FIND_FILE, NO_ACTION, OOS. For FIND_FILE and non-actions, Verifier may intentionally report unscored/unsupported; inspect statuses rather than assuming complete verification.

## Colab execution

Prerequisite: GPU CUDA enabled, `bitsandbytes>=0.46.1` installed, repository cloned and up-to-date. Provide actual, exact checkpoint paths; `--base-verifier-dir` contains `model.safetensors`, `tokenizer/`, `encoder_config/`; `--qwen-adapter-dir` contains `adapter_model.safetensors` and `adapter_config.json`.

```bash
python scripts/run_batch_v33.py \
  --project-root . \
  --registry examples/verifier_v33/registry.json \
  --base-verifier-dir 'PATH_TO_VERIFIER_BASE' \
  --v31-overlay 'PATH_TO_TASK_OVERLAY' \
  --v31-calibration research/verifier/reports/v3_1/calibration.json \
  --qwen-adapter-dir 'PATH_TO_QWEN_ADAPTER' \
  --virtual-inventory-json examples/verifier_v33/virtual_inventory.json \
  --cases-json examples/verifier_v33/text_cases.json \
  --device cuda \
  --output-dir artifacts/local/v33_batch
```

Progress is by case after a **single initial model load**. Actual time remaining is unknown until generation completes. Outputs:

- `cases_summary.jsonl`: one compact row per case, with actual vs expected intent/slots, resolver status, model scores, and fail-closed decision.
- `results.jsonl`: unabridged per-case output for debugging.
- `summary.json`: separate fixture exact-match and NLU+Resolver pass counts, pipeline errors, verifier-status distribution and research routes.

`fixture_exact_fraction` is only strict intent+slot exact match on 8 handcrafted examples. It is **not** an ASR WER, production accuracy, Verifier calibration guarantee, or proof of OS readiness. `text_nlu_resolver_pass_count` additionally checks expected resolver status. Check every case's `verifier_status` separately.

## Reuse a saved real Whisper ASR output

`control750_runtime.py` on Windows can save a `result.json` containing a nested `asr_result`. Copy it securely to the Colab runtime or use an approved local environment. Add `--asr-json '/path/to/result.json'` (repeat the flag for multiple speech samples), optionally alongside `--cases-json`. This consumes actual recognized text and ASR metadata; **this script does not record audio itself**, and transfer between Windows and Colab is not automatic.

Do not count unlabeled ASR inputs toward fixture exact-match accuracy. Any genuine microphone-to-executor run still requires trusted Windows inventory, fresh file-existence/preflight checks, explicit policy and user confirmation, safe executor, postcondition verification, and independent evaluation. `execution_authorized` must always be false for this research CLI.

## Offline tests

```bash
python -m unittest discover -s tests/integration -p 'test_batch_v33.py' -v
```