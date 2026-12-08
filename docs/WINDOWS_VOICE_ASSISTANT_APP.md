# Windows desktop architecture — Desktop 1.0.5 source review

This document describes the inspected runtime, not an approved public release or native acceptance result. For setup, use [Windows quick start](WINDOWS_EASY_SETUP.md). Historical 1.0.3 documentation remains in the private development repository.

## Runtime flow

| Stage | Source / responsibility |
| --- | --- |
| Qt application | src/desktop_app/entrypoint.py, customer_window.py: input, model selection and user review |
| ASR | src/desktop_app/models.py and customer_audio.py: local Whisper decoding |
| NLU | src/nlu/unified_runtime.py and model_backends.py: intent and BIO slots using T36 or Qwen |
| Resolution | src/resolver/er_runtime.py: grounded candidates and entity roles |
| Verifier | src/verifier and v33_integration: semantic/task diagnostics and policy evidence |
| Decision and clarification | src/desktop_app/service.py and clarification modules: review or reject proposals |
| Execution | src/desktop_app/executor.py and windows_io.py: approval checks, native action and postconditions |

## Safety boundary

File operations require explicit confirmation, approved roots, current path and identity checks, no replacement of existing destinations, and postcondition checks. The executor consumes review tokens and checks expiry. Eligible OPEN_APP and FIND_FILE have separate opt-in automatic gates; file mutations do not inherit those settings. Cancel and new requests invalidate pending reviews. Unverified app launches and partial I/O failures are not reported as verified success.

The verifier's semantic/task evidence does not itself authorize Windows actions. Synthetic calibration must not be described as deployment reliability. Some tasks and evidence may be unknown or unsupported.

## Runtime and model limits

The current Qt desktop supports CPU Whisper, CPU T36, CPU verifier and CUDA Qwen. The standalone ASR research runtime is separate. Project checkpoints are manual-only; setup can obtain the upstream Qwen base and dependencies. The validation branch removes external T36 helper execution; real model parity and asset integrity remain open. See [security](../SECURITY.md) and [model register](MODELS_AND_DATA.md).

Microphone audio is captured in a temporary file and normally disposed of after transcription. Approved app IDs, workspace paths and model selections are persisted locally. Logs may contain sensitive environment information. See [privacy](../PRIVACY.md).

## Tests

The existing test suite includes desktop, integration, verifier, ASR and packaging tests. The historical resolver regression test has been restored from 1.0.5, but not rerun. No test command has been executed as part of this documentation review. Run native tests on disposable Windows workspaces only after the open integrity gates are resolved. See [validation plan](REPRODUCIBILITY.md).
