# Voice Action Desktop

**Vantage Labs · Applied AI Research & Engineering**

A local Windows voice-to-action research prototype that interprets English speech or text and proposes controlled desktop actions. It integrates Whisper ASR, joint intent and slot learning, entity resolution, neural verification, and independent action authorization.

> **Private development repository.** The integrated Desktop 1.0.5 source includes publication-review fixes and the original research history. It is not an approved public release. Historical model archives, research data, notebooks and internal records are retained; publication requires separate privacy, rights and validation checks.

## Start here

| I want to… | Go to |
| --- | --- |
| Run the Windows application | [Quick start](docs/WINDOWS_EASY_SETUP.md) · [راهنمای فارسی](docs/WINDOWS_USER_GUIDE_FA.md) |
| Understand the system | [Architecture](docs/WINDOWS_VOICE_ASSISTANT_APP.md) |
| Find code, research or build files | [Repository map](docs/PROJECT_MAP.md) |
| Prepare trusted model releases | [Models and data](docs/MODELS_AND_DATA.md) |
| Review experiments and results | [Validation status](docs/VALIDATION_STATUS.md) · [Reproducibility](docs/REPRODUCIBILITY.md) |
| Build or publish a release | [Release gates](docs/RELEASE_REVIEW.md) |

## How it works

```mermaid
flowchart LR
  A[Speech] --> B[Whisper ASR]
  T[Text] --> N
  B --> N[Qwen / DistilBERT NLU]
  N --> E[Entity resolution]
  E --> V[Verifier and policy]
  V --> R[Preflight and review]
  R --> X[Authorized Windows action]
  X --> C[Postcondition checks]
```

| Capabilities | Example |
| --- | --- |
| Open applications | Open Notepad |
| Find files | Find report.pdf |
| Copy or move files | Copy report.pdf to Archive |
| Rename files | Rename report.pdf to final.pdf |
| Create folders | Create a folder called Drafts in Documents |

NO_ACTION and OOS do not authorize execution. Consequential file changes require explicit confirmation, approved workspace roots and independent checks. Eligible app launch and search have separately gated opt-in automation. Verifier confidence alone is not execution permission.

## Windows quick start

Windows x64 and Python 3.11; Qwen requires compatible NVIDIA CUDA. The current desktop configuration uses CPU for Whisper, T36 and the verifier. Select trusted, team-authorized model releases; historical assets in this repository are not automatically approved for use or redistribution.

```powershell
py -3.11 -m venv .venv-desktop
.\.venv-desktop\Scripts\python.exe -m pip install -r requirements-desktop-app.txt
.\.venv-desktop\Scripts\python.exe -m src.desktop_app.entrypoint
```

Install an appropriate PyTorch build using its official instructions. The above is source setup, not a verified offline installer. See the quick start and model register before loading models. Use disposable test folders.

## Project team

| Member | Primary research and engineering contributions |
| --- | --- |
| [Amirhossein Beigi](https://github.com/amirbeigi-dev) | Joint NLU, DistilBERT T36, Qwen LoRA, entity resolution, evaluation, verifier refinements and integration |
| [Barbod Borhani](https://github.com/borhanibarbod) | Whisper ASR, LoRA, Control750, audio preparation, Windows application and packaging |
| [Mansoureh Fahimi](https://github.com/MansourehFahimi) | Neural verifier, semantic/task verification, calibration, decision policy and integration |

The original Git authorship is retained in this organization repository. Roles are not exclusive and commit counts are not a measure of research contribution. See [CONTRIBUTORS](CONTRIBUTORS.md), [AUTHORS](AUTHORS.md), [provenance](PROVENANCE.md) and [software citation](CITATION.cff). Scholarly author order and rights remain subject to team approval.

## Repository layout

| Area | Contents |
| --- | --- |
| [src/](src/) · [v33_integration/](v33_integration/) | Application and integration runtime |
| [configs/](configs/) · [schemas/](schemas/) | Configuration and contracts |
| [tests/](tests/) · [acceptance/](acceptance/) | Regression and native validation |
| [packaging/](packaging/) | Windows build and installer sources |
| [notebooks/](notebooks/) · [research/](research/) | Training and experimental workflows |
| [results/](results/) · [data/](data/) · [models/](models/) | Historical evidence, data and model materials; private review required |
| [docs/](docs/) | Guides, provenance and research records |

The [repository map](docs/PROJECT_MAP.md) distinguishes active product paths from historical research. No files were moved or deleted during organization setup.

## Research status and release policy

Evaluation targets: ASR WER/CER; NLU intent accuracy, typed slot F1 and joint exact match; grounded entity resolution; verifier calibration and risk–coverage; native execution postconditions. Historical synthetic and smoke-test results are documented separately from independent release-matched evidence.

[Security](SECURITY.md) · [Privacy](PRIVACY.md) · [Third-party notices](THIRD_PARTY_NOTICES.md) · [License status](LICENSE_STATUS.md)

Apache-2.0 is a proposal, not a granted source license. Do not make this repository public or redistribute its historical contents until the complete tree and history, asset rights, contributor privacy, dependency licenses and applicable release gates have been reviewed.
