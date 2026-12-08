# Voice Action Desktop

**Vantage Labs | Local Voice-to-Action AI for Windows**

Voice Action Desktop is a research-driven Windows assistant that turns spoken or typed English into grounded desktop actions. Rather than executing a transcript directly, it recognizes speech, understands intent and arguments, resolves the requested entities, evaluates semantic and task evidence, and independently authorizes the action.

The project combines adapted Whisper ASR, joint intent and slot learning with DistilBERT, Qwen LoRA inference, entity resolution, and a neural verifier. It is designed to study how these components work together under acoustic errors, ambiguous requests and execution constraints.

> **Status:** Integrated research source based on Desktop 1.0.5 with publication-review fixes. The available [Windows release](https://github.com/Vantage-AILabs/Voice-Action-Desktop/releases/tag/windows-v2026.11.21.1) is the earlier online installer, preserved at its original source commit. It is not a binary build of the current main branch.

## Capabilities

- **Voice and text input:** local Whisper recognition, push-to-talk recording and typed commands.
- **Structured command understanding:** eight intent labels, five slot roles, Qwen primary inference and DistilBERT T36 fallback.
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
| Semantic | Qwen3-4B-Instruct-2507 with QLoRA; DistilBERT T36 joint intent/BIO fallback |
| Resolution | Exact, lexical and constrained entity matching |
| Verification | Semantic/task scores, calibration and evidence-aware policy |
| Desktop | PySide6/Qt interface, workspace approvals and Windows execution |

Model confidence is not execution permission. The verifier cannot independently authorize file mutations. Unverified outcomes, ambiguity and missing evidence must not be described as successful actions.

## Quick start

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

The research evaluates ASR WER/CER, intent and slot accuracy, joint exact match, grounded entity resolution, semantic/task calibration, risk–coverage, and native execution outcomes. Historical synthetic evaluations and smoke tests are separated from independent release-matched results.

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

[Apache-2.0](LICENSE) covers authorized original team-owned source code. See [license scope](LICENSE_STATUS.md) for third-party materials, models, data and binaries, which retain separate terms. See [1.0.5 source and historical installer inventory](docs/RELEASE_NOTES_1.0.5.md) for distribution status.
