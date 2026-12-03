"""Manual Windows OPEN_APP executor pilot. Never accepts NLU/model output.

Only explicitly approved local Windows app names are eligible. A separate
interactive confirmation is mandatory for actual launch. This module does
NOT grant voice pipeline execution permission or bypass verifier policy.
"""
from __future__ import annotations

import os
from pathlib import Path
import re
import subprocess

from src.integration.windows_apps import build_registry
from src.integration.windows_preflight import check_open_app_preflight


# Pilot only supports shell:AppsFolder IDs, not executable paths, URL schemes,
# shell commands, Steam URIs, or administrative utilities.
_SAFE_APP_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._!+-]{0,255}\Z")
_PROTECTED_NAMES = {
    "command prompt", "windows powershell", "windows powershell (x86)",
    "windows powershell ise", "windows powershell ise (x86)",
    "terminal", "registry editor", "control panel", "settings",
    "task manager", "task scheduler", "services", "computer management",
    "windows security", "windows defender firewall with advanced security",
    "run",
}


def prepare_manual_open_app(app_name: str, registry: dict, inventory: list[dict], *,
                            approved_app_id: str | None = None) -> dict:
    """Preview one locally approved app with a fresh Windows inventory."""
    result = {
        "status": "blocked", "reason_code": "invalid_target",
        "app_name": None, "windows_app_id": None,
        "confirmation_phrase": None, "execution_authorized": False,
        "source": "manual-user-choice-not-model",
    }
    if not isinstance(app_name, str) or not app_name.strip():
        return result
    if not isinstance(registry, dict) or registry.get("registry_kind") != "windows_startapps_approved_v1":
        result["reason_code"] = "invalid_registry"
        return result
    if not isinstance(inventory, list):
        result["reason_code"] = "invalid_inventory"
        return result

    try:
        # Check local registry content has its expected fingerprint. A stale or
        # edited registry cannot supply a valid authorization.
        canonical = build_registry(inventory, previous=registry,
                                   preserve_unavailable=approved_app_id is not None)
    except (TypeError, ValueError, KeyError):
        result["reason_code"] = "invalid_registry"
        return result
    if canonical != registry:
        result["reason_code"] = "registry_changed_or_stale"
        return result

    selected = [entry for entry in registry.get("entities", [])
                if isinstance(entry, dict)
                and entry.get("name", "").casefold() == app_name.strip().casefold()
                and (approved_app_id is None or entry.get("windows_app_id") == approved_app_id)]
    if len(selected) != 1:
        result["reason_code"] = "app_not_uniquely_approved"
        return result
    target = selected[0]
    name = target["name"]
    app_id = target.get("windows_app_id")
    if not isinstance(app_id, str) or not _SAFE_APP_ID.fullmatch(app_id):
        result["reason_code"] = "unsupported_app_id_form"
        return result
    if name.casefold() in _PROTECTED_NAMES:
        result["reason_code"] = "protected_system_app"
        return result

    proposal = {
        "schema_version": "0.1",
        "intent": "OPEN_APP",
        "resolution_status": "complete",
        "workspace_version": registry["workspace_version"],
        "arguments": {
            "app_id": target["entity_id"],
            "source_id": None, "destination_id": None,
            "new_name": None, "query": None,
        },
    }
    preflight = check_open_app_preflight(proposal, registry, inventory)
    if preflight["status"] != "passed":
        result["reason_code"] = "preflight_" + preflight["reason_code"]
        return result
    result.update({
        "status": "ready_for_manual_confirmation",
        "reason_code": "approved_current_app",
        "app_name": name, "windows_app_id": app_id,
        "confirmation_phrase": "OPEN " + name,
    })
    return result


def launch_confirmed_manual_app(
    plan: dict, typed_confirmation: str, *, launcher=None,
    windows_dir: str | Path | None = None,
) -> dict:
    """Launch ONLY after an exact typed confirmation and verified local plan.

    The caller must regenerate the plan from a second fresh Windows inventory
    immediately before this call. No shell=True or model text is ever used.
    """
    if not isinstance(plan, dict) or plan.get("status") != "ready_for_manual_confirmation":
        return {"status": "blocked", "reason_code": "invalid_plan"}
    if (
        not isinstance(typed_confirmation, str)
        or typed_confirmation != plan.get("confirmation_phrase")
    ):
        return {"status": "cancelled", "reason_code": "confirmation_mismatch"}
    app_id = plan.get("windows_app_id")
    if (
        not isinstance(app_id, str)
        or not _SAFE_APP_ID.fullmatch(app_id)
        or plan.get("source") != "manual-user-choice-not-model"
        or plan.get("app_name", "").casefold() in _PROTECTED_NAMES
    ):
        return {"status": "blocked", "reason_code": "invalid_launch_target"}
    if os.name != "nt" and launcher is None:
        return {"status": "blocked", "reason_code": "windows_only"}

    explorer = Path(windows_dir or os.environ.get("WINDIR", r"C:\Windows")) / "explorer.exe"
    if launcher is None and not explorer.is_file():
        return {"status": "blocked", "reason_code": "explorer_not_found"}
    try:
        # shell:AppsFolder resolves the approved Windows AppID. An argv list
        # avoids shell command parsing/injection; no model content is used.
        (launcher or subprocess.Popen)(
            [str(explorer), r"shell:AppsFolder" + "\\" + app_id],
            shell=False,
        )
    except OSError as exc:
        return {"status": "failed", "reason_code": "os_launch_error",
                "error_type": type(exc).__name__}
    return {
        "status": "launch_requested",
        "reason_code": "os_request_submitted_postcondition_unverified",
        "app_name": plan["app_name"], "windows_app_id": app_id,
    }
