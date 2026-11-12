# Run ALL Synthetic Dataset V2 evaluations (no microphone, no manual tests)

This archive is meant to be **extracted into the project repository root**, adding:

- `scripts/evaluate_synthetic_v2.py` — resumable, full-run harness
- `data/synthetic/Voice_Assistant_Dataset_V2/` — complete Dataset V2 and manifest
- `tests/integration/test_synthetic_v2_evaluator.py` — offline integrity tests

It does not replace any existing ASR, NLU, Verifier, or Executor source files.

## In Windows PowerShell (project root)

After extracting this archive to the repo root, run:

```powershell
$qpy = "D:\AI_Models\Qwen4B\venv\Scripts\python.exe"
& $qpy -m scripts.evaluate_synthetic_v2 --phase all
```

That's all. The script validates the manifest and runs, in **separate subprocesses**:

1. **3,040 Qwen forward inferences:** both reference paraphrases for every one of 1,520 original goals across all six splits, with all eight intents. Uses a fabricated, detached registry for the dataset; compares intent, slots and resolved synthetic entity IDs against independent programmatic goals.
2. **6,080 semantic Verifier inferences:** all positive and negative candidate pairs, batched (32 by default) on CUDA after Qwen exits. Uses the checkpoint `D:\AI_Models\Verifier\release` and pinned SHA-256; produces *uncalibrated* semantic logits. Synthetic negative proposals may not be accepted by the stricter live `SemanticRuntime.score` identity/slot-provenance gate. This dedicated offline scoring deliberately exercises the underlying semantic head directly and must not be interpreted as live deployment verification.
3. **360 Dialogue Manager fixture tests:** all ambiguity and missing-field fixtures plus a sample reply per case. No OS actions.
4. **Summary report:** JSON metrics by split and intent, NLU error CSV, and all raw JSONL results.

### Outputs

- `artifacts/local/eval_v2/nlu_results.jsonl`
- `artifacts/local/eval_v2/semantic_results.jsonl`
- `artifacts/local/eval_v2/dialogue_results.jsonl`
- `artifacts/local/eval_v2/summary.json`
- `artifacts/local/eval_v2/nlu_failures.csv`
- `artifacts/local/eval_v2/synthetic_registry.json`

The `artifacts/local` location is private and gitignored by the integration branch. The command always processes **every case** unless the user interrupts it. If interrupted, run the identical command again: already completed rows are read from JSONL and skipped. The Qwen/Verifier phases run in distinct child processes so GPU memory is released between model loads. The only modeled desktop state is fictional and the script never invokes any executor or Windows preflight.

If CUDA is unavailable or the Verifier batch is too large, retry `--verifier-device cpu` or `--batch-size 8`. Completed Qwen rows are preserved.

### Optional quick integrity checks (not a replacement for full run)

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests/integration -p test_synthetic_v2_evaluator.py -v
```

### What it does NOT prove

All data is computer-generated text. No user's recorded audio is needed; however results do not measure real ASR errors, field performance, or safe real-world no-confirmation execution. The dataset explicitly marks synthetic pair `y_sem` and leaves `y_task` unknown. Raw sigmoid scores are *not calibrated confidence*. No training or production threshold is performed here. Keep `final_test` logically held out for model-selection work; results are reported per split and must not be used to tune against final test.
