# Voice Action Desktop

Voice Action Desktop is a Windows application for English voice and text commands. You can launch an approved app, find a file or organize files inside a workspace you choose. Before changing a file, the app shows the proposed operation and asks for confirmation.

[Windows packages](docs/RELEASE_NOTES_1.0.5.md) · [Run from source](#quick-start) · [See sample commands](#supported-intents) · [Explore the pipeline](#architecture) · [Review the results](#research-and-validation)

[Watch the 25-second demo](https://github.com/Vantage-AILabs/Voice-Action-Desktop/blob/main/docs/DEMO.md) · [Download MP4](https://github.com/Vantage-AILabs/Voice-Action-Desktop/raw/main/docs/images/voice-action.mp4) · [Windows 1.0.5 release](https://github.com/Vantage-AILabs/Voice-Action-Desktop/releases/tag/windows-v1.0.5-offline)

**Windows x64** — Save [download.py](https://github.com/Vantage-AILabs/Voice-Action-Desktop/releases/download/windows-v1.0.5-offline/download.py) in an empty folder. With Python 3.10 or newer, open a terminal there and run `py download.py Lite` (2.10 GiB, CPU) or `py download.py Full` (10.35 GiB, adds Qwen on compatible NVIDIA systems). The script assembles and verifies one ZIP. [Installation guide](https://github.com/Vantage-AILabs/Voice-Action-Desktop/blob/main/docs/RELEASE_NOTES_1.0.5.md)

![Voice Action Desktop with a microphone input, command field and six quick commands](docs/images/voice-action-assistant.png)

*Desktop 1.0.3 research interface. Controls may differ in later versions.*

## Capabilities

- **Voice and text input:** local Whisper recognition, push-to-talk recording and typed commands.
- **Structured command understanding:** eight intent labels, five slot roles, and explicit model selection. The packaged Desktop initially selects DistilBERT T36 when no preference is saved; Qwen can be selected on compatible systems. An unavailable selected model does not trigger a silent switch. See [model-selection behavior](docs/nlu/UNIFIED_RUNTIME.md).
- **Grounded entity resolution:** match applications and files against approved inventory and workspace roots.
- **Clarification and review:** request missing information or disambiguate competing candidates before execution.
- **Neural verification:** semantic and task evidence with calibration and decision-policy diagnostics.
- **Controlled execution:** explicit confirmation for file changes, gated optional app launch/search automation, and native postcondition checks.

### Supported intents

| Intent | Example | Expected behavior |
| --- | --- | --- |
| OPEN_APP | Open Notepad | Launch an approved application |
| FIND_FILE | Find report.pdf | Search within approved locations |
| COPY_FILE | Copy report.pdf to Archive | Copy to the reviewed destination |
| MOVE_FILE | Move budget.xlsx to Backup | Move the reviewed source |
| RENAME_FILE | Rename report.pdf to final.pdf | Rename without overwriting |
| CREATE_FOLDER | Create a folder called Drafts in Documents | Create a folder in the approved workspace |
| NO_ACTION | Do not open Notepad | No execution |
| OOS | Tell me today's news | Reject unsupported requests |

The six action intents are distinct from the two non-execution intents. The five slot roles are APP, SOURCE, DESTINATION, NEW_NAME and QUERY.

## Architecture

```mermaid
flowchart TD
    A[Microphone audio] --> B[Whisper ASR]
    T[Typed command] --> N
    B --> N[Qwen LoRA or DistilBERT T36]
    N --> E[Intent and slots]
    E --> R[Entity resolution]
    R --> V[Semantic and task verifier]
    V --> P[Policy and independent preflight]
    P --> D{Decision}
    D -->|Unclear| C[Clarify and re-evaluate]
    C --> N
    D -->|Unsupported or unsafe| S[No execution]
    D -->|Eligible| U[Review and authorization]
    U --> X[Windows executor]
    X --> Y[Postcondition verification]
```

| Layer | Implementation |
| --- | --- |
| Acoustic | Whisper Large V3 Turbo, Control750 / LoRA research |
| Semantic | Qwen3-4B-Instruct-2507 with QLoRA or DistilBERT T36 for joint intent and BIO slot prediction |
| Resolution | Exact, lexical and constrained entity matching |
| Verification | Semantic/task scores, calibration and evidence-aware policy |
| Desktop | PySide6/Qt interface, workspace approvals and Windows execution |

Model confidence is not execution permission. The verifier cannot independently authorize file mutations. Unverified outcomes, ambiguity and missing evidence must not be described as successful actions.

## Quick start

The source distribution requires local model files. Check the [model register](docs/MODELS_AND_DATA.md) before installing dependencies. On a CPU-only machine, select DistilBERT T36 explicitly. To try a first command, approve Notepad and type `Open Notepad`. Leave automation off while you check the proposed target.

**Requirements:** Windows x64, Python 3.11, and trusted compatible local model releases. The current desktop uses CPU for Whisper, DistilBERT and the verifier; Qwen NF4 requires a compatible NVIDIA CUDA GPU.

From the repository root in PowerShell:

```powershell
py -3.11 -m venv .venv-desktop
.\.venv-desktop\Scripts\python.exe -m pip install -r requirements/desktop-app.txt
.\.venv-desktop\Scripts\python.exe -m src.desktop_app.entrypoint
```

Use the official PyTorch instructions for the appropriate CPU or CUDA wheel. Select authorized model paths in Models, approve an application and a disposable workspace, then enter an English command. Review and confirm the proposed action where required.

Windows setup, start, diagnostics and build shortcuts are grouped in [scripts/windows/](scripts/windows/). See the [Windows setup guide](docs/WINDOWS_EASY_SETUP.md) and [model register](docs/MODELS_AND_DATA.md). Source setup is not an approved offline installer.

## Repository structure

```text
src/                 Application and AI runtime
  asr/               Acoustic processing
  nlu/               Intent and slot inference
  resolver/          Entity resolution
  verifier/          Verification and calibration
  integration/v33/   V3.3 research integration
  desktop_app/       Windows application

research/            Experiments and evidence
  notebooks/         Training and experiment notebooks
  results/           Historical evaluation results
  verifier/          Verifier research reports
requirements/        Python dependency specifications
scripts/             Utilities and Windows shortcuts
  windows/           Setup, launch, diagnostics and build
packaging/           Windows distribution and installer recipes
tests/               Regression tests
acceptance/          Native validation
docs/                Guides and research documentation
  archive/           Historical runbooks and release notes
```

For the full layout, including datasets, models, schemas and retained historical release files, see [Project map](docs/PROJECT_MAP.md).

## Research and validation

The team evaluated the speech recognizer in the Desktop 1.0.3 study. Adapting Whisper reduced word errors on English commands but increased them on conversational speech.

| Evaluation set | Recordings | Frozen Whisper Turbo WER | Control750 WER |
| --- | ---: | ---: | ---: |
| SLURP test | 13,078 | 17.67% | 10.39% |
| EdAcc, marker-filtered | 9,228 | 23.46% | 25.45% |

These rates measure transcription under the project scoring rules. They do not measure successful Windows actions. In 180 synthetic speech trials, 149 actions succeeded on the first attempt. The other 31 required typed input, including every rename trial. Three targeted replays also produced incorrect automatic searches after rejection. Later source revisions added route checks. The historical results do not establish the behavior of a new installation.

For command understanding, DistilBERT T36 was scored on exact match, where the intent and every slot must be correct.

| Synthetic test set | Exact matches | Rate |
| --- | ---: | ---: |
| T27 diagnostic | 666 / 800 | 83.25% |
| T32 held-out commands | 519 / 640 | 81.09% |
| T33 new destinations | 586 / 640 | 91.56% |
| T34 new entity names | 528 / 640 | 82.50% |

All four sets are synthetic, and the team inspected them during development. They are not independent blind tests and do not predict accuracy with real users. The [T36 status report](docs/nlu/PROJECT_STATUS_T36.md) has the full record.

- [Research evidence and validation status](docs/VALIDATION_STATUS.md)
- [Reproducibility plan](docs/REPRODUCIBILITY.md)
- [Release readiness](docs/RELEASE_REVIEW.md)

## Team

| Contributor | Research and engineering focus |
| --- | --- |
| [Amirhossein Beigi](https://github.com/amirbeigi-dev) | Joint NLU, DistilBERT, Qwen LoRA, entity resolution, evaluation and integration |
| [Barbod Borhani](https://github.com/borhanibarbod) | Whisper ASR, LoRA, Control750, audio preparation, Windows application and packaging |
| [Mansoureh Fahimi](https://github.com/MansourehFahimi) | Semantic/task verification, calibration, decision policy and verifier integration |

The organization repository retains the original Git authorship. Roles overlap where work was collaborative; commit counts are not research contribution percentages.

[Authors](AUTHORS.md) · [Contributors](CONTRIBUTORS.md) · [Source provenance](PROVENANCE.md) · [Citation](CITATION.cff) · [Plain-text citation](CITATION.txt)

## Security, privacy and licensing

The software is designed for local inference, but setup may need internet access. Use trusted model releases and approved paths only. Historical assets and Git history retain their original provenance and applicable permissions; repository publication does not grant separate model or dataset redistribution rights.

[Security](SECURITY.md) · [Privacy](PRIVACY.md) · [Third-party notices](THIRD_PARTY_NOTICES.md) · [License status](LICENSE_STATUS.md)

[Apache-2.0](LICENSE) covers authorized original team-owned source code. See [license scope](LICENSE_STATUS.md) for third-party materials, models, data and binaries, which retain separate terms. See [1.0.5 downloads and checksums](docs/RELEASE_NOTES_1.0.5.md) for distribution status.
