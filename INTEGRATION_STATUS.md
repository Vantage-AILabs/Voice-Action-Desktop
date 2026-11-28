# Integration master — current checkpoint (2026-11-12)

Canonical development branch: **`integration/desktop-e2e-v1`**. This repository is the single source of code, contracts, tests, and small release reports. Large model weights, full JSONL scores, training notebooks, and bulky datasets are kept in **Google Drive Working Master**, with exact links in [`docs/VERIFIER_RELEASE_INDEX.md`](docs/VERIFIER_RELEASE_INDEX.md).

## Status in one minute

- Repository already contained the Whisper/ASR, UnifiedNLURuntime (Qwen primary, DistilBERT fallback), Resolver, DesktopDryRun, Dialogue and read-only policy framework.
- **V3:** dual-head research task-head overlay trained; synthetic-only calibration; raw task head badly accepted injected missing-resource faults.
- **V3.1:** conditional Task Head and synthetic virtual hard gate; V3.1 overlay frozen as current research weights.
- **V3.2:** strict registry evidence proof and cross-split threshold audit. **0/144** threshold pairs met the audit rule; auto-accept deliberately disabled.
- **V3.3:** dual-head read-only adapter for existing `DesktopDryRun`, V3.2 guard and simulated review routing. **15/15 offline unit tests passed** and **7/7 real-checkpoint scripted smoke cases passed** in Colab.
- **NOT YET TESTED:** single-run live Qwen → real Resolver → Verifier → Decision end-to-end, real speech/Whisper, current Windows OS existence and permissions, auto-execution. Tests/benchmarks from synthetic V2 are retrospective.

## Shortest next step

1. Read [`docs/VERIFIER_QUICK_RUN.md`](docs/VERIFIER_QUICK_RUN.md).
2. Run `python -m unittest discover -s tests/integration -p 'test_v33*.py' -v` on the integration branch.
3. In a prepared GPU environment with the Qwen LoRA adapter and the exact V3.1 verifier weights, run `scripts/run_project_v33.py` for actual **text-only** read-only Qwen+Resolver+Verifier+Decision observation.
4. Save actual JSON outputs, count valid/blocked/review and producer errors, then run an independently created holdout. Do not promote the synthetic calibration to deployment.

**No Windows OS action is authorized by this change.** Legacy execution modules are not changed.
