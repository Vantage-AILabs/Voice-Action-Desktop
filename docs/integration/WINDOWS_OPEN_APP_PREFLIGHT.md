# Windows OPEN_APP preflight — no execution

Current integration is **observational**. The Qwen model and Resolver can
recognize registered apps, but that does not authorize launching them.
The verifier currently reports uncalibrated logits, not reliable q_sem/q_task.
The policy output will still be observed_reject/hard_checks_required.

On Windows, the optional read-only preflight compares the proposal to:
1. the explicitly approved local registry (not the shared demo registry);
2. the current version fingerprint of that registry;
3. the stable entity ID and original Windows AppID;
4. a fresh Get-StartApps inventory; and
5. exact AppID and application display name, with no duplicate IDs.

Use this command from the repository root in PowerShell, after creating
artifacts/local/registry/windows_apps.json with windows_app_registry:

    $qpy = "D:\AI_Models\Qwen4B\venv\Scripts\python.exe"
    & $qpy -m scripts.smoke_desktop_pipeline `
      --text "open app chat gpt" `
      --request-id windows-preflight-001 `
      --registry "artifacts\local\registry\windows_apps.json" `
      --qwen-adapter-dir "D:\AI_Models\Qwen4B\adapter" `
      --verifier-release-dir "D:\AI_Models\Verifier\release" `
      --windows-preflight

Inspect windows_app_preflight.status and windows_app_preflight.reason_code.
Expected when still installed and approved:
- status: passed
- reason_code: approved_id_still_installed
- execution_authorized: false

The overall pipeline remains observational, with execution_authorized: false
and (at this stage) reason_code: hard_checks_required from policy. No app opens.
If the app is uninstalled, renamed, its AppID changes, the registry is stale,
or Windows inventory is unavailable, preflight status is blocked.

This does NOT validate that an AppID is safe to launch, nor implement the
required confirmation, calibrated verifier, trusted policy, OS launch,
privilege restrictions, or actual postcondition checks. Never treat a
passing preflight as an execution token. Do not launch Windows shell
commands directly from any ASR/NLU text.

Offline tests (no Windows, GPU or model downloads required):

    .\.venv\Scripts\python.exe -m unittest discover -s tests/integration -v
