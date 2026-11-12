# Windows Voice Action Assistant — reviewable implementation

> نسخهٔ جدید: فایل `VoiceActionAssistant-Setup.exe` برنامه و نصب‌کننده را در یک فایل دارد. مدل‌های کمبود را دانلود می‌کند؛ برای فایل‌های خصوصی یا خطای دانلود، انتخاب دستی پوشه/فایل/ZIP حفظ شده است. راهنمای جدید: [WINDOWS_EASY_SETUP.md](WINDOWS_EASY_SETUP.md). مراحل دستی زیر همچنان قابل استفاده‌اند.

Branch: `feature/windows-voice-assistant-app`, based on integration commit
`dc1d1eca30d05de53daf9032e56587a6162d0eba`. The integration branch is unchanged.

## Setup and launch

1. On Windows 10/11, install Python 3.11 x64 with Tcl/Tk and the `py` launcher.
2. Check out this feature branch. Double-click `Setup_Voice_Assistant.cmd`.
   This creates `.venv-desktop`, separate from the existing project environment.
3. For Qwen, prepare a CUDA-enabled PyTorch installation matching your GPU;
   verify `torch.cuda.is_available()` inside `.venv-desktop`. The generic pip
   resolver does not guarantee a CUDA wheel. Install the wheel appropriate to
   the machine using the [official PyTorch selector](https://pytorch.org/get-started/locally/).
4. Reuse your existing extracted releases. Do not copy/download weights that
   are already on D:. Open `Start_Voice_Assistant.cmd` and configure their paths
   in **Model Lab**. No private weights or base models download automatically.
5. In **Approvals**, discover installed apps with Get-StartApps. Select the
   desired apps, then explicitly approve them. Unselected apps stay disabled.
   Duplicate display names cannot be approved in this release. Approve dedicated
   file workspace folders; whole drives, network shares and system directories
   are rejected. Revoke roots or apps here whenever needed.
6. Click **Load configured models for daily use** in Assistant. Qwen loads first;
   DistilBERT remains available if Qwen cannot load. Load Verifier and optionally
   Whisper. Loading daily models unloads Lab instances to avoid duplicate GPU
   allocation. Start with Whisper on CPU and Verifier/T36 on CPU on a small GPU.
7. Type an English command or record five seconds. Inspect the recognized text,
   parser/fallback status, resolver output, verifier diagnostics and exact paths.
   Type the fresh `CONFIRM ...` phrase and click **Execute reviewed action**.
   Each review expires after two minutes and is usable once. Cancel or edit text
   to invalidate it. Nothing runs just because a model or research policy scores
   an action highly.

The entry point is also `python -m src.desktop_app.gui` from the repository root.
Local configuration is `%LOCALAPPDATA%\VoiceActionAssistant\desktop-config.json`.
It contains private app IDs, root paths and release selections; never commit it.
Microphone audio remains in memory and is not retained by this application.

## Release selection

| Component | Select locally | Behavior |
| --- | --- | --- |
| Whisper | CT2 release directory containing `model.bin`, `config.json`, preferably `export-metadata.json` | Uses existing Control750 decoding and verifies manifest hashes when present; CPU int8 or CUDA float16 |
| Qwen primary | Complete `adapter_final` directory | Fixed base identity `Qwen/Qwen3-4B-Instruct-2507`, 4-bit NF4, CUDA, existing LoRA; public base must already be cached |
| DistilBERT fallback | Extracted T36-B release with `portable_inference.py` and `model/model.pt` | Existing portable helper and decoder, CPU |
| V3.3 verifier | Base checkpoint directory plus V3.1 overlay and calibration paths | Existing SHA-bound `DualHeadResearchScorer`, same registry instance as resolver, no virtual inventory |

Use only the project's trusted releases: T36's portable Python helper is executable
code. Selecting a different release is a local operator decision, never model output.
The Lab loads and checks each component independently and has no executor. To check
Verifier inference, load a Qwen or T36 parser in Lab too and enter a grounded command.

## Drive inspection performed before reuse (2026-11-12)

These are inspected existing assets, not newly created copies:

- [Complete original Qwen adapter](https://drive.google.com/drive/folders/1AIjxJ2jXZuzB8HgEVp6L_EwfGdik-T0p):
  `adapter_config.json`, `adapter_model.safetensors` (11,815,504 bytes), tokenizer,
  vocabulary and chat template were listed. The copied folders
  `1HBPUhA46W8M2hwSNmCDnG9XMl5QAh_Qr` and `1Gf8MevlnJQ09WpLrAxY99RziqK1lZc-_`
  returned empty/incomplete listings; do not use those as a complete release.
- [T36-B ZIP](https://drive.google.com/file/d/16BhXHnq3qziBrLwB1e3OMsKT_A5kn3g3/view):
  245,339,016 bytes, found in the original recovery folder. Reuse an already
  extracted local copy before downloading this archive.
- [Verifier base release](https://drive.google.com/drive/folders/1uQwuQHF0f2Vett54mX9gN4sSMT6up_1g):
  `model.safetensors` (265,970,144 bytes), tokenizer and encoder config listed.
  Overlay/calibration lineage remains the one in [the release index](VERIFIER_RELEASE_INDEX.md).
- Whisper's existing local Control750 path and release identity are documented
  in [ASR_CONTROL750_HANDOFF.md](ASR_CONTROL750_HANDOFF.md).

No model weights were downloaded, retrained, or modified in this implementation.

## Execution and limits

Supported: OPEN_APP, FIND_FILE, COPY_FILE, MOVE_FILE, RENAME_FILE, CREATE_FOLDER.
NO_ACTION and OOS never produce execution reviews. Missing or ambiguous targets
must be clarified by repeating the command with exact names or the full indexed
path; there is no silent fuzzy target choice or inferred destination.

All operations require confirmation, including search and app launch. The app
builds the resolver registry from approved apps and a fresh approved-root index.
Consequential actions bind source identity/content and destination parent identity
at preview; recheck occurs after native ancestor locks are acquired. Windows
handles reject reparse points, deny source writers/replacement and pin ancestors.
Copy uses CREATE_NEW; move/rename use a no-replace, same-volume handle rename.
No shell receives model-generated text. Symlinks/junctions, hardlinked source
files, unsafe names, ADS/traversal paths, network roots, whole drives, overwrites,
folder moves/copies and cross-volume moves are refused. File mutations are limited
to 512 MiB; inventory to 10,000 entries; search returns at most 100 literal-name
matches and reports truncation. Copy transfers the main file contents; it does
not preserve all NTFS metadata, ACLs, alternate streams or timestamps.

Postconditions inspect destination content hashes and source retention/removal.
An I/O or verification failure reports failure and asks the operator to inspect
possible partial output. There is no automatic rollback or retry.

OPEN_APP revalidates a fresh Get-StartApps inventory and the approved AppID before
launch. Visible packaged-app process identities are checked afterward. Apps
whose identity cannot be verified (often unpackaged desktop apps), inaccessible
windows or a timeout return **unverified**, never success just because Explorer
accepted the request. A previously running visible approved app satisfies the
presence postcondition; a new process is not guaranteed.

V3.3 calibration is synthetic research evidence. `q_task` stays unavailable with
no real deployment evidence; FIND_FILE is outside its task scoring support.
The UI shows those limits. Explicit human review and deterministic OS safety
checks are the execution authority in this release; no synthetic threshold can
skip them. The original DesktopDryRun and ResearchPipelineV33 continue to return
`execution_authorized=false` and have no OS execution capability.

## Validation and remaining acceptance work

Run focused portable checks:

```powershell
.venv-desktop\Scripts\python.exe -m pip install pytest
.venv-desktop\Scripts\python.exe -m pytest -q tests/desktop_app tests/integration/test_unified_nlu_runtime.py tests/integration/test_windows_app_registry.py tests/integration/test_windows_preflight.py tests/executor/test_manual_windows_open_app.py tests/resolver/test_er_runtime_contract.py tests/integration/test_desktop_dry_run.py tests/integration/test_dialogue_routing.py
```

`test_windows_native.py` performs actual Windows handle-based operations only in
pytest's disposable folders. It is skipped on Linux. Run it once on Windows
before using the new executor with valuable files; record output and OS/Python
versions. Then use one dedicated scratch workspace for a microphone→Qwen/T36→
resolver→V3.3→confirmation→execution acceptance session. Include cancellation,
existing destination, missing destination, ambiguous names and outside-root input.
Do not repeatedly run synthetic smoke tests as a substitute for this session.

This development host has no Windows desktop, CUDA model weights or microphone.
Portable checks do not establish native Windows, full-model or microphone success.
The GUI is implemented but still requires that Windows acceptance session.

### Development validation recorded

On the Linux development host, 122 focused portable/integration checks passed
with five native Windows cases skipped. Two additional app-verification routing
checks passed. These use real temporary filesystem operations for portable
executor checks and controlled parser/scorer/launcher fixtures for gate behavior;
they are not live-model or Windows evidence. Python compilation passed.
The V3.3 Torch-specific test module could not collect because Torch is absent
on this host; its earlier results are not claimed as new validation.

The native handle design follows Microsoft's
[CreateFileW contract](https://learn.microsoft.com/en-us/windows/win32/api/fileapi/nf-fileapi-createfilew),
[FILE_RENAME_INFO](https://learn.microsoft.com/en-us/windows/win32/api/winbase/ns-winbase-file_rename_info)
and [reparse-point guidance](https://learn.microsoft.com/en-us/windows/win32/fileio/reparse-points-and-file-operations).
