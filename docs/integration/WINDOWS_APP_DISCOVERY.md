# Safe Windows application registry discovery

The local installer/first-run setup can discover Start-menu apps on the actual
Windows machine using Get-StartApps. Windows AppIDs are NEVER hardcoded for
a particular laptop. Users approve which apps voice commands can identify.
A separate, later executor must enforce additional safety checks.

From repository root (in PowerShell):

    .\.venv\Scripts\python.exe -m scripts.windows_app_registry --list

To register three approved apps, including safe spoken aliases:

    .\.venv\Scripts\python.exe -m scripts.windows_app_registry --approve "ChatGPT" "Google Chrome" "Visual Studio Code" --alias "Google Chrome=Chrome" --alias "Visual Studio Code=VS Code"

ChatGPT also gets a generic CamelCase alias Chat GPT, allowing the ASR phrase
open app chat gpt to be recognized. ChatGPT Classic remains a separate candidate
and is NOT approved by that command.

After installing new programs, rescan without granting new approvals:

    .\.venv\Scripts\python.exe -m scripts.windows_app_registry --refresh

Revoke an approved app:

    .\.venv\Scripts\python.exe -m scripts.windows_app_registry --revoke "ChatGPT"

The user-specific registry is created at
artifacts/local/registry/windows_apps.json, already gitignored. Never commit
this inventory. Only approved, still-present Windows AppIDs are exported.
The workspace version is fingerprinted from approved content and changes
when an approved AppID, app name or alias changes. Cached ActionProposals
from a different version are invalid.

Test this generated registry with the dry-run pipeline (separate GPU venv):

    & "D:\AI_Models\Qwen4B\venv\Scripts\python.exe" -m scripts.smoke_desktop_pipeline --text "open app chat gpt" --request-id registry-voice-1 --registry "artifacts\local\registry\windows_apps.json" --qwen-adapter-dir "D:\AI_Models\Qwen4B\adapter" --verifier-release-dir "D:\AI_Models\Verifier\release"

Offline regression tests (no audio or model weights needed):

    .\.venv\Scripts\python.exe -m unittest discover -s tests/integration -v

Safety boundaries:
- Get-StartApps is an inventory, not evidence that a program is safe to launch.
- Discovery uses a fixed read-only command and never runs AppIDs or model text.
- No newly installed app is implicitly approved at refresh.
- Duplicate display names fail closed during name-based approval.
- This is an application inventory only; files/folders require a separate
  user-scoped, allowlisted filesystem registry.
- Windows launch, privileged tools, command execution, mutation actions and
  untrusted paths are not implemented here.
- The verifier is uncalibrated; complete resolution is never execution authority.
