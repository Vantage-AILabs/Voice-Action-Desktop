"""Read-only Windows Start-app discovery and explicit local approval."""
from __future__ import annotations
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile


def _valid_entry(value: object) -> dict | None:
    if not isinstance(value, dict):
        return None
    name, app_id = value.get("Name"), value.get("AppID")
    if not isinstance(name, str) or not isinstance(app_id, str):
        return None
    if any(ord(c) < 32 for c in name + app_id):
        return None
    name, app_id = name.strip(), app_id.strip()
    if not (0 < len(name) <= 256 and 0 < len(app_id) <= 2048):
        return None
    return {"Name": name, "AppID": app_id}


def parse_start_apps_json(raw: str) -> list[dict]:
    payload = json.loads(raw.lstrip("\ufeff"))
    entries = payload if isinstance(payload, list) else [payload]
    if len(entries) > 10000:
        raise ValueError("Too many Windows app candidates")
    unique = {}
    for candidate in entries:
        entry = _valid_entry(candidate)
        if entry is not None:
            unique[(entry["Name"].casefold(), entry["AppID"])] = entry
    if not unique:
        raise ValueError("No valid Windows app candidates")
    return sorted(unique.values(), key=lambda e: (e["Name"].casefold(), e["AppID"]))


def discover_start_apps(*, runner=None) -> list[dict]:
    """Run a fixed, read-only Windows command; never interpolate model output."""
    if os.name != "nt":
        raise OSError("Windows Get-StartApps requires Windows")
    command = (
        "$ErrorActionPreference='Stop'; "
        "[Console]::OutputEncoding = New-Object System.Text.UTF8Encoding($false); "
        "Get-StartApps | Select-Object Name, AppID | ConvertTo-Json -Compress -Depth 3"
    )
    options = {"creationflags": subprocess.CREATE_NO_WINDOW} if runner is None else {}
    result = (runner or subprocess.run)(
        ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", command],
        capture_output=True, text=True, encoding="utf-8-sig", timeout=45, check=True, **options,
    )
    return parse_start_apps_json(result.stdout)


def _select_by_name(entries: list[dict], name: str) -> dict:
    matches = [e for e in entries if e["Name"].casefold() == name.strip().casefold()]
    if len(matches) != 1:
        raise ValueError(f"Ambiguous or missing app name {name!r}: {len(matches)} matches")
    return matches[0]


def _stable_id(app_id: str) -> str:
    return "app_" + sha256(app_id.encode("utf-8")).hexdigest()[:20]


def build_registry(
    discovered: list[dict], *, previous: dict | None = None,
    approve_names: list[str] | None = None,
    custom_aliases: dict[str, list[str]] | None = None,
    revoke_names: list[str] | None = None,
    approve_ids: list[str] | None = None,
    revoke_ids: list[str] | None = None,
    preserve_unavailable: bool = False,
) -> dict:
    """Only explicitly approved IDs can be resolved. Refresh never auto-approves."""
    installed = {entry["AppID"]: entry for entry in discovered}
    approved: dict[str, tuple[dict, list[str]]] = {}
    if previous is not None:
        if previous.get("registry_kind") != "windows_startapps_approved_v1":
            raise ValueError("Not an approved Windows Start-app registry")
        for old in previous.get("entities", []):
            if not isinstance(old, dict) or not isinstance(old.get("windows_app_id"), str):
                raise ValueError("Invalid previous registry entry")
            app_id = old["windows_app_id"]
            if app_id not in installed and not preserve_unavailable:
                continue
            if old.get("entity_id") != _stable_id(app_id):
                raise ValueError("Approved AppID/entity ID mismatch")
            old_aliases = old.get("aliases", [])
            if not isinstance(old_aliases, list) or not all(
                isinstance(a, str) and a.strip() and len(a) <= 256 for a in old_aliases
            ):
                raise ValueError("Invalid approved aliases")
            entry = {'Name': old['name'], 'AppID': app_id} if preserve_unavailable else installed[app_id]
            approved[app_id] = (entry, old_aliases)
    for app_id in revoke_ids or []:
        approved.pop(app_id, None)
    for app_id in approve_ids or []:
        if app_id not in installed:
            raise ValueError('Selected app is no longer in the inventory')
        inherited = approved.get(app_id, (None, []))[1]
        approved[app_id] = (installed[app_id], inherited)
    for name in revoke_names or []:
        matches = [key for key, (entry, _) in approved.items()
                   if entry["Name"].casefold() == name.strip().casefold()]
        if len(matches) != 1:
            raise ValueError(f"Cannot uniquely revoke {name!r}")
        del approved[matches[0]]

    approved_names = {n.strip().casefold() for n in (approve_names or [])}
    additions = {n.strip().casefold(): v for n, v in (custom_aliases or {}).items()}
    if set(additions) - approved_names:
        raise ValueError("Aliases must refer to explicitly approved names")
    for name in approve_names or []:
        entry = _select_by_name(discovered, name)
        app_id = entry["AppID"]
        inherited = approved.get(app_id, (None, []))[1]
        extras = additions.get(name.strip().casefold(), [])
        if not all(isinstance(a, str) and a.strip() and len(a) <= 256 for a in extras):
            raise ValueError("Invalid spoken alias")
        approved[app_id] = (entry, inherited + extras)

    entities = []
    for app_id, (entry, custom) in approved.items():
        name = entry["Name"]
        # Generic, no hardcoded device-specific names: ChatGPT -> Chat GPT.
        split_name = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", name)
        aliases = []
        for alias in [split_name, *custom]:
            alias = alias.strip()
            if alias and alias.casefold() != name.casefold() and alias.casefold() not in [
                a.casefold() for a in aliases
            ]:
                aliases.append(alias)
        entities.append({
            "entity_id": _stable_id(app_id),
            "entity_type": "app",
            "name": name,
            "aliases": aliases,
            "active": True,
            "source": "Get-StartApps",
            "windows_app_id": app_id,
        })
    entities.sort(key=lambda e: (e["name"].casefold(), e["entity_id"]))
    if len({_e["entity_id"] for _e in entities}) != len(entities):
        raise ValueError("Stable app ID collision")
    canonical = json.dumps(entities, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return {
        "registry_kind": "windows_startapps_approved_v1",
        "workspace_version": "winapps-v1-" + sha256(canonical.encode("utf-8")).hexdigest()[:16],
        "entities": entities,
    }


def save_registry(registry: dict, path: str | Path) -> None:
    """Write atomically to a local, gitignored file, never to source control."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix=path.name + ".", suffix=".tmp", delete=False) as file:
            temp = Path(file.name)
            json.dump(registry, file, indent=2, ensure_ascii=False)
            file.write("\n")
        os.replace(temp, path)
    finally:
        if temp and temp.exists():
            temp.unlink()


def load_registry(path: str | Path) -> dict | None:
    path = Path(path)
    if not path.is_file():
        return None
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("Malformed local registry")
    return value
