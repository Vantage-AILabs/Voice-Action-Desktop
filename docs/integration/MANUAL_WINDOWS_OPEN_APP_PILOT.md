# Manual Windows OPEN_APP actuator pilot (no model execution)

This is a deliberately separate smoke test of the Windows launcher.
It NEVER takes an ASR transcript, a Qwen/DistilBERT prediction, verifier logits,
or a model-proposed app ID as permission to execute.

Prerequisites:
- Windows user has created the approved local registry with
  python -m scripts.windows_app_registry --approve "ChatGPT" "Google Chrome".
- The registry is at artifacts/local/registry/windows_apps.json.
- Get-StartApps still contains the exact registered Windows AppID and name.

1. Preview a launch target (nothing opens):

    .\.venv\Scripts\python.exe -m scripts.manual_open_app_pilot --app "ChatGPT"

Expect status: ready_for_manual_confirmation; execution_authorized: false.
A preview is not authorization.

2. ONLY if the displayed AppID and app name match your choice, request
   a manual launch:

    .\.venv\Scripts\python.exe -m scripts.manual_open_app_pilot --app "ChatGPT" --execute

Type exactly OPEN ChatGPT at the terminal prompt. Enter or any other text
cancels the launch. The CLI re-reads the approved registry and freshly queries
Get-StartApps before issuing a request to Windows Explorer using a fixed
explorer.exe path and an approved shell:AppsFolder\<AppID> target,
passed as an argv list with shell=False. The output launch_requested means
an OS request was submitted, NOT that an application window was verified.

Safety restrictions:
- All launches are user-selected and explicitly confirmed. No silent execution.
- No NLU or verifier inference runs as part of this manual pilot.
- No executable paths, scripts, shell commands, URLs, Steam URIs, or AppIDs
  containing path separators are accepted.
- Known privileged/admin/system apps are excluded from this pilot even if
  approved in the discovery registry.
- A local registry mismatch, an uninstalled/renamed app, a changed ID, or
  an edited registry version blocks the request.
- No file operations, elevated privileges or process termination are supported.
- Do not wire this pilot directly to the current voice dry-run:
  the Verifier remains uncalibrated, q_sem/q_task are null, and
  the voice policy correctly retains execution_authorized=false.
- A full voice executor requires calibrated/pinned verification or an audited
  fail-closed rules fallback, bound proposal and confirmation, OS checks,
  and postcondition reporting.

Offline test:

    .\.venv\Scripts\python.exe -m unittest discover -s tests/executor -v
