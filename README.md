# Voice Action Desktop

**Vantage Labs — Windows voice-to-action research prototype**

Voice Action Desktop interprets English speech or text and proposes local Windows actions. It combines Whisper ASR, intent classification and BIO slot extraction, entity resolution, neural verification diagnostics, and an independent confirmation and execution layer.

**Release status:** private documentation review based on Desktop 1.0.5. Not an approved public release. Model weights, installers and raw datasets are not included; code licensing, security remediation, asset rights and native acceptance remain open.

## Architecture

```mermaid
flowchart TD
  A[English speech] --> B[Whisper ASR]
  T[Typed command] --> N
  B --> N[DistilBERT T36 or Qwen LoRA]
  N --> E[Entity resolution]
  E --> V[Verifier and policy diagnostics]
  V --> P[Workspace and action preflight]
  P --> R[Review / clarification / rejection]
  R --> X[Authorized Windows action]
  X --> C[Postcondition checks]
```

The verifier is research evidence, not an independent authority to mutate files. Consequential file actions require explicit confirmation; eligible app launch and read-only search have separately gated opt-in automation. Uncertain or unverified outcomes must not be treated as success.

## Supported commands

| Intent | Example |
| --- | --- |
| OPEN_APP | Open Notepad |
| FIND_FILE | Find report.pdf |
| COPY_FILE | Copy report.pdf to Archive |
| MOVE_FILE | Move budget.xlsx to Backup |
| RENAME_FILE | Rename report.pdf to final.pdf |
| CREATE_FOLDER | Create a folder called Drafts in Documents |
| NO_ACTION / OOS | No execution |

Use only explicitly approved applications and disposable workspace folders when testing.

## Windows quick start

Windows x64, Python 3.11 (offline packaging targets 3.11.9), and an NVIDIA CUDA-compatible environment for Qwen are prerequisites. The source-only review does not include the trained checkpoints.

From the repository root in PowerShell:

```powershell
py -3.11 -m venv .venv-desktop
.\.venv-desktop\Scripts\python.exe -m pip install -r requirements-desktop-app.txt
.\.venv-desktop\Scripts\python.exe -m src.desktop_app.entrypoint
```

Use an appropriate PyTorch CPU or CUDA wheel from the official PyTorch instructions. This general source setup is not the locked offline installer build. Select authorized, trusted local model releases in Models; review [model requirements](docs/MODELS_AND_DATA.md) before loading. Do not load untrusted model bundles. The validation branch replaces external T36 helper execution with repository-controlled code; actual prediction parity remains untested.

Whisper, DistilBERT and verifier use CPU in the current desktop model configuration; Qwen uses CUDA. The standalone Control750 research script is separate. See [Windows quick start](docs/WINDOWS_EASY_SETUP.md), [Persian guide](docs/WINDOWS_USER_GUIDE_FA.md) and [release validation](docs/RELEASE_REVIEW.md).

## Research and reproducibility

ASR: WER/CER; NLU: intent accuracy, typed slot span F1 and joint exact match; entity resolution: grounded entity accuracy; verifier: calibration, risk–coverage and unknown evidence handling; executor: native postconditions. These are evaluation targets, not claimed results. Release-matched measurements and independent holdout evidence are pending. See [reproducibility plan](docs/REPRODUCIBILITY.md) and [validation status](docs/VALIDATION_STATUS.md).

## Team and citation

See [contributors](CONTRIBUTORS.md), [source provenance](PROVENANCE.md) and the draft [software citation](CITATION.cff). The software author order, affiliations and release metadata remain subject to team approval. Cite the software separately from any eventual research paper.

## Security, privacy and rights

- [Security policy and known issues](SECURITY.md)
- [Privacy and local data handling](PRIVACY.md)
- [Third-party notices register](THIRD_PARTY_NOTICES.md)
- [License status](LICENSE_STATUS.md)

The proposed Apache-2.0 license is not granted by this draft. Do not redistribute the project code, trained checkpoints or bundled binaries on the basis of this review alone.
