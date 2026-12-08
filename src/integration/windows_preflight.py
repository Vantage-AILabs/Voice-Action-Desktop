"""Read-only, fail-closed Windows OPEN_APP preflight; never executes actions.

Passing checks only means a local approved entity is still installed.
No policy acceptance, verifier calibration, user confirmation, or execution
authorization is supplied by this module.
"""
from __future__ import annotations
from src.integration.windows_apps import _stable_id


def check_open_app_preflight(
    proposal: dict | None,
    registry: dict | None,
    installed_apps: list[dict],
) -> dict:
    """Compare the proposed stable ID to approved registry and current StartApps.

    The caller MUST supply a freshly discovered inventory from the current
    machine. Injecting it here makes the logic testable without Windows.
    """
    output = {
        "status": "blocked",
        "reason_code": "invalid_proposal",
        "app_name": None,
        "windows_app_id": None,
        "execution_authorized": False,
    }

    def block(reason):
        output["reason_code"] = reason
        return output

    if not isinstance(proposal, dict) or proposal.get("schema_version") != "0.1":
        return block("invalid_proposal")
    if proposal.get("intent") != "OPEN_APP":
        return block("unsupported_intent")
    if proposal.get("resolution_status") != "complete":
        return block("incomplete_proposal")
    arguments = proposal.get("arguments")
    if not isinstance(arguments, dict) or not isinstance(arguments.get("app_id"), str):
        return block("invalid_arguments")
    if any(arguments.get(field) is not None for field in
           ("source_id", "destination_id", "new_name", "query")):
        return block("unexpected_arguments")
    if not isinstance(registry, dict) or registry.get("registry_kind") != "windows_startapps_approved_v1":
        return block("not_local_approved_registry")
    if proposal.get("workspace_version") != registry.get("workspace_version"):
        return block("stale_workspace_version")

    approved = registry.get("entities")
    if not isinstance(approved, list):
        return block("invalid_approved_registry")
    matches = [app for app in approved if isinstance(app, dict)
               and app.get("entity_id") == arguments["app_id"]]
    if len(matches) != 1:
        return block("app_not_approved_or_duplicate")
    app = matches[0]
    app_id = app.get("windows_app_id")
    name = app.get("name")
    if (
        app.get("entity_type") != "app" or app.get("active") is not True
        or app.get("source") != "Get-StartApps"
        or not isinstance(app_id, str) or not app_id.strip()
        or not isinstance(name, str) or not name.strip()
        or app.get("entity_id") != _stable_id(app_id)
    ):
        return block("invalid_approved_app_identity")
    # Reject a modified registry containing multiple entries for the same Windows target.
    if sum(1 for item in approved if isinstance(item, dict)
           and item.get("windows_app_id") == app_id) != 1:
        return block("duplicate_windows_app_id")

    if not isinstance(installed_apps, list):
        return block("invalid_current_inventory")
    currently_installed = [
        item for item in installed_apps
        if isinstance(item, dict) and item.get("AppID") == app_id
    ]
    if len(currently_installed) != 1:
        return block("app_missing_or_duplicate_in_windows")
    if currently_installed[0].get("Name") != name:
        return block("installed_app_name_changed")
    output.update({
        "status": "passed",
        "reason_code": "approved_id_still_installed",
        "app_name": name,
        "windows_app_id": app_id,
    })
    return output
