# Historical setup and recovery guide

Originally contributed by Barbod Borhani in [PR #1](https://github.com/amirbeigi-dev/Whisper-Powered-Voice-to-Action-Desktop-Assistant/pull/1). The backup utility below remains available as a separate manual tool. The early scaffold and empty-requirements statements in the original guide describe October 2026, not the current Desktop 1.0.3 release. For current setup, use [DESKTOP-NOTES.md](../DESKTOP-NOTES.md), [Windows installation](WINDOWS_INSTALL_FA.md) and [easy setup](WINDOWS_EASY_SETUP.md). No new Windows backup test was performed during consolidation.

# Setup and recovery

## Environment

Use Python 3.11 as the initial baseline. From the repository root on Windows:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe --version
.\.venv\Scripts\python.exe -m pip --version
```

Install Microsoft's Python, Pylance and Jupyter extensions in VS Code. Run Python: Select Interpreter and choose .venv\Scripts\python.exe. Create .venv only when missing. Current requirements files are empty; future dependencies still need selection and compatibility testing.

The existing .gitignore excludes .venv, local environment secrets, local data, audio and common model formats. Verify ignores before staging. Use task branches and PRs for shared changes.

## Verified Git backup

After reviewing and committing changes:

```powershell
.\.venv\Scripts\python.exe scripts\backup_repository.py --output "$HOME\VoiceAssistantBackups"
```

The tool refuses dirty working trees and output paths inside the repository. It creates a ZIP with a verified repository.bundle and backup-metadata.json, plus a .zip.sha256 sidecar. Keep both in an independent backup location. This is manual; no scheduled backup is enabled.

Scope: local Git refs and HEAD. Fetch remote work before backup if needed. Ignored/untracked files, datasets, models, Git LFS payloads, submodule repositories, PRs, issues and repository settings are excluded. Back up data and weights separately with versions and checksums. A source snapshot ZIP is not a Git history backup.

## Restore

Compare the ZIP hash with the saved sidecar, extract and clone into a new directory:

```powershell
Get-FileHash "C:\Backups\backup.zip" -Algorithm SHA256
Expand-Archive "C:\Backups\backup.zip" "C:\Backups\unpacked"
git clone "C:\Backups\unpacked\repository.bundle" "C:\Projects\VoiceAssistant-Restored"
git -C "C:\Projects\VoiceAssistant-Restored" rev-parse HEAD
```

Compare HEAD with backup-metadata.json; explicitly check out the recorded HEAD if needed. Change origin from the bundle path to the project's GitHub URL before future fetch/push. Recreate .venv and restore matching data/model versions separately. Never overwrite an existing working copy during recovery.

## Before training

This repository remains an early scaffold. Contracts, Schema and initial fixtures do not establish an implemented end-to-end system. Validate dependencies, datasets and splits, contracts, a pipeline smoke test, GPU access and checkpoint save/resume. Record commit, dependency/model versions, configuration, seed, data split IDs, metrics and checkpoint hashes for every run.

Keep account identities and private Drive links in a personal setup record outside this shared repository.

## Validation

A temporary-repository backup/clone round trip, SHA256 and file-content checks, dirty-tree rejection and internal-output rejection passed. Windows execution still needs a local check. No training was performed by this setup change.
