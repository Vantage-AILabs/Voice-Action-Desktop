# Whisper-Powered-Voice-to-Action-Desktop-Assistant

A local Windows voice assistant using Whisper ASR, joint NLU, entity resolution and neural verification for safe voice-controlled desktop actions.

## Current desktop source

This consolidation retains the Desktop 1.0.3 application snapshot (commit [`5222373`](https://github.com/amirbeigi-dev/Whisper-Powered-Voice-to-Action-Desktop-Assistant/commit/5222373a28983420cf47368a7695d4eb20ab9062)). The current Windows application supports spoken and typed commands, approved apps/folders, action previews and confirmation, Qt interface and model setup. Start with [Desktop 1.0.3 quick start](DESKTOP-NOTES.md).

- [Persian user guide](docs/WINDOWS_USER_GUIDE_FA.md)
- [Windows installation](docs/WINDOWS_INSTALL_FA.md)
- [Model setup and manual fallback](docs/WINDOWS_EASY_SETUP.md)
- [Windows build workflow](https://github.com/amirbeigi-dev/Whisper-Powered-Voice-to-Action-Desktop-Assistant/actions/workflows/windows-desktop-package.yml)
- [Published releases](https://github.com/amirbeigi-dev/Whisper-Powered-Voice-to-Action-Desktop-Assistant/releases)

The published Windows release from 2026-11-21 predates the three most recent Desktop 1.0.3 commits; build the current source for a matching installer. Large model weights and private datasets are prepared separately; see the model setup documentation. The source consolidation does not constitute a new Windows/model test or a new executable release.

## Architecture and team

Whisper ASR → NLU (Qwen / DistilBERT) → entity resolution → verifier and policy → Windows action handling. Runtime permissions and confirmation are governed by the application, not by experimental verifier metrics.

See [Team contributions](CONTRIBUTORS.md) for Barbod Borhani, Amirhossein Beigi and Mansoureh Fahimi, with links to original work. See [Branch history and research index](docs/BRANCH_HISTORY.md) for immutable historical source, experiments and their limits. Research-only notebooks are not automatically executed or promoted. [Manual Git backup and recovery](docs/SETUP_AND_RECOVERY.md) is separate from model/data backups.
