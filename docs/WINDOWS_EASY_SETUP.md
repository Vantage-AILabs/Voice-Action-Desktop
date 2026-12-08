# Automatic setup with manual fallback

Download `VoiceActionAssistant-Setup.exe` from the successful Windows package
artifact. Run it. The executable contains only the application source/resources,
not private model weights, personal settings or execution approvals.

The launcher extracts a versioned application to
`%LOCALAPPDATA%\VoiceActionAssistant\app\<revision>`. It reuses an existing app
runtime when found through saved model paths/runtime pointers; otherwise it creates
`%LOCALAPPDATA%\VoiceActionAssistant\runtime`. On first setup, Python 3.11 x64 is
installed through winget if missing. Pip dependencies are installed in that isolated
runtime. NVIDIA detection selects the CUDA wheel; an already working CUDA PyTorch
is reused. Compatible NVIDIA drivers remain a machine prerequisite; the installer
does not change drivers or install unrelated system software.

A visible setup console reports progress. It then tries each model independently:

1. Preserve manually selected model folders and existing per-model device settings.
2. Search only known model folders, nearby saved paths and bounded Downloads paths.
   Multiple existing releases require an explicit manual choice.
3. Try missing project files from the fixed Drive release IDs. Public downloads
   use HTTPS with bounded connection/read timeouts. No browser cookies are read,
   sharing permissions are never changed, and no account credentials are embedded.
4. Check published sizes, release hashes where available and file formats. ZIPs
   extract into new managed directories with traversal/link/Windows-name checks.
   Existing user model folders are never overwritten.
5. Reuse a complete public Qwen base in the Hugging Face cache, or download the
   fixed `Qwen/Qwen3-4B-Instruct-2507` base through the official Hub client. This
   can require several GiB. Download failures keep the local/manual base option.
6. Save model choices without changing approved apps, file roots or confirmations.
   Open the application even if some model downloads need manual attention.

Models remain outside the app version folders. Private Drive files cannot be
read without access. A private/unavailable source becomes `manual_required`,
with the source link and the original manual folder/file/ZIP controls available.
Automatic preparation checks files, not live inference accuracy; it never trains
or grants permission for desktop execution. The user must still approve apps,
workspace roots and each consequential action.

## Model Lab changes

Each model now has its own tab, persistent form and read-only device dropdown.
Qwen is CUDA-only in this NF4 release; the other components offer CPU/CUDA and
actually receive the chosen device. Unsaved edits survive tab changes. Save one
or all forms explicitly. Inspecting files, loading in Lab and loading in Assistant
are distinct operations. An always-visible table reports each model's preparation,
Lab load state, Assistant load state and errors. Whisper is listed explicitly.

Model paths and Qwen's optional base path use **Choose folder**. Verifier overlay
uses **Choose file** filtered to `.safetensors`; calibration uses **Choose file**
filtered to `.json`. These are files, not directories. **Import model ZIP manually**
is also available. **Prepare all models automatically** can be retried from the
Lab after a manual selection. Saving or preparing a model does not silently load
it onto the GPU or change desktop approvals.

## Updates and recovery

Close the old application before opening a new setup EXE so that multiple GPU
model instances do not compete for memory. Settings remain in the same
`desktop-config.json`; existing valid model paths are reused. Previous app
versions and user files are retained. No environment or model folder is deleted.
If startup fails, read `%LOCALAPPDATA%\VoiceActionAssistant\logs\desktop.log`.
Preparation outcomes are in `logs\model-setup.json`. Model download retries restart
a failed file; complete verified files and Hub cache downloads are reused.

The portable ZIP and manual setup scripts remain available for advanced/offline
installation. `VoiceActionAssistant.exe --setup` reruns setup explicitly. A Windows
build verifies the embedded executable with `--check`, executes native disposable
filesystem tests, runs Windows PowerShell preflight and tests real Tk widgets.
No CI result implies successful full-model inference on the user's GPU.
