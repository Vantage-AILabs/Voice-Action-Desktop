# Windows source quick start — Desktop 1.0.5 review

This guide replaces the earlier automatic private-Drive download instructions. It applies to the source review, not an approved offline installer. Windows x64 and Python 3.11 are required; the offline build targets 3.11.9. Use an NVIDIA GPU and a compatible CUDA PyTorch build for Qwen. No trained weights or executable installers are provided in this source snapshot.

## Source setup

From the repository root in PowerShell:

```powershell
py -3.11 -m venv .venv-desktop
.\.venv-desktop\Scripts\python.exe -m pip install -r requirements/desktop-app.txt
.\.venv-desktop\Scripts\python.exe -m src.desktop_app.entrypoint
```

Follow https://pytorch.org/get-started/locally/ for the appropriate CPU or CUDA wheel. The general requirements are ranges; the locked release105 wheel sets are separate. No fresh installation test has been recorded for this export.

## Models

Select authorized local releases in Models. All four project checkpoint sources are manual-only. The setup may locate existing compatible folders; Qwen base preparation can access the Hugging Face Hub. The validation branch pins the Hub revision and uses a repository-controlled T36 helper; local asset identity and inference tests remain open. Never load a model bundle from an untrusted source.

| Model | Current desktop device |
| --- | --- |
| Whisper Control750 | CPU |
| DistilBERT T36-B | CPU |
| R2 verifier | CPU |
| Qwen | CUDA |

See [model requirements](MODELS_AND_DATA.md). Model preparation checks files, not accuracy. Load only after trusted paths are selected.

## First command

Approve Notepad and a dedicated disposable workspace. Type Open Notepad or record an English command. The current Qt interface supports push-to-talk (default F8 while focused) or manual start/stop. Review the result; use the displayed confirmation code or supported voice confirmation. Cancel if the proposed action is wrong. Keep optional app-launch/search automation disabled during initial tests. The executor verifies outcomes where supported.

## Diagnostics

Local configuration and logs are stored under the application state directory (often LocalAppData). Source and packaged variants may use different state directories. Never share settings or diagnostics unredacted. See [privacy](../PRIVACY.md).

## Packaging

`scripts/windows/Build_Windows_App.cmd` builds the general launcher package; it is not the historical 1.0.5 Lite/Full offline installer. The latter requires original R2 stages and approved assets. See [release review](RELEASE_REVIEW.md). Neither package is approved for public redistribution yet.
