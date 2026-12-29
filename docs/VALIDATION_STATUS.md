# Phase 6 validation status — review draft

This review was written before the Windows 1.0.5 packages were published on 27 December 2026. See the [1.0.5 release notes](RELEASE_NOTES_1.0.5.md) for the published packages. The gates listed at the end of this page were open when the review was written, and publishing the packages does not by itself close them.

The following summarizes source changes and historical research reports. No new inference, Windows acceptance or independent benchmark was run during this review.

## Technical changes awaiting test execution

- T36 backend imports the repository-controlled src/nlu/t36_portable.py rather than executable Python supplied by a selected model folder. The helper is derived from the existing tracked T36-B helper, uses weights_only=True and local-only config/tokenizer loads. Legacy bundle discovery still expects the old marker; unknown weights/configs remain untrusted. Verify prediction parity against the approved T36 release.
- General Qwen Hub setup and default Hub backend use the historical release revision cdbee75f17c01a7cc42f958dc650907174af0554. Explicitly supplied local base directories still need authenticated file-manifest verification.
- Restored tests/resolver/test_er_runtime_contract.py from Desktop 1.0.5, identical Git blob. Added focused T36 external-helper and Qwen revision regression tests. Updated local-state ignore patterns.
- The source launcher stages Python files under src/nlu; the historical offline installer rebuild reuses older R2 stages and must not be assumed to contain these fixes.

## Historical evidence (not new results)

| Component | Recorded result | Scope |
| --- | --- | --- |
| ASR Control750 | Two development fixtures matched across three repetitions; one reported microphone command recognized | November 6 Windows smoke, separate GPU runtime; not WER/CER or the current CPU desktop validation |
| T36-B | 955/1000 joint exact (95.50%) | Reused synthetic model_select |
| T36-B | 519/640 joint exact (81.09%) | T32 synthetic diagnostic, not an independent blind test |
| T36-B | 586/640 (91.56%) and 528/640 (82.50%) | T33 novel destination and T34 novel entity synthetic diagnostics |
| Qwen LoRA | 200/200 joint exact (100%) | Reused synthetic selection examples |
| Verifier R2 | Semantic 92.65% (4080 cases); task 95.00% (3600 labeled, 480 UNKNOWN) | Fresh family-disjoint synthetic holdout; historical audit reported recomputed matrices |
| Verifier R2 | COPY_FILE semantic 68.75%, task 78.57% | Systematic false rejects on one synthetic variant; not resolved |

Historical internal source reports: docs/ASR_CONTROL750_HANDOFF.md (2026-11-06), docs/nlu/PROJECT_STATUS_T36.md (2026-11-08), docs/nlu/UNIFIED_RUNTIME.md, docs/V3_STAGE01_R2_ACTUAL_RESULTS_AUDIT_20261120.md. These remain in the private development history; underlying raw evidence, model bytes and independent release-matched metrics were not reverified here. Do not add headline accuracy or zero-false-accept claims to public marketing. The R2 report also records calibration saturation and false positives on other splits.

## Test commands (not executed in this review)

From a clean authorized checkout on Windows with Python 3.11 and appropriate dependencies installed:

```powershell
python -m compileall -q src
python -m pytest -q tests/integration/test_t36_trusted_helper.py tests/desktop_app/test_model_setup.py tests/resolver/test_er_runtime_contract.py tests/integration/test_unified_nlu_runtime.py
python -m pytest -q tests/desktop_app tests/integration tests/packaging tests/verifier tests/asr tests/resolver
```

Record source SHA, Python/dependency versions, test output and failures. Mock-based success does not establish actual model inference. Test CPU Lite and supported CUDA Full using approved model assets, all actions and negative cases, live microphone, archive safety, temporary-file cleanup, network behavior, install/uninstall, signatures and payload hashes. Never run file mutation tests in a valuable workspace.

## Remaining gates

- Exact model/data rights and code license approval by rights holders.
- T36 parity and trusted weights/config/tokenizer checks; Qwen local-base identity and real CPU/GPU inference.
- Independent ASR/NLU/resolver/verifier evaluation and native Windows postconditions.
- Dependency vulnerabilities, actual binary SBOM/redistribution notices, final secret scan and public export manifest.
- Release version selection after validated code changes; do not reuse historical 1.0.5 installer as a matching binary.
