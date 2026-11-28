"""Pilot manual, confirmed Windows app launch (no voice/model authorization).

Examples:
  python -m scripts.manual_open_app_pilot --app "ChatGPT"
  python -m scripts.manual_open_app_pilot --app "ChatGPT" --execute
"""
import argparse
import json
from pathlib import Path

from src.executor.windows_open_app import (
    launch_confirmed_manual_app, prepare_manual_open_app,
)
from src.integration.windows_apps import discover_start_apps, load_registry


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--app", required=True,
                        help="One exact approved StartApps display name")
    parser.add_argument("--registry", type=Path,
                        default=Path("artifacts/local/registry/windows_apps.json"))
    parser.add_argument("--execute", action="store_true",
                        help="Request launch only after an exact, interactive confirmation")
    args = parser.parse_args()

    registry = load_registry(args.registry)
    if registry is None:
        parser.error("Local app registry not found; register approved apps first.")
    plan = prepare_manual_open_app(args.app, registry, discover_start_apps())
    print(json.dumps(plan, indent=2, ensure_ascii=False))
    if plan["status"] != "ready_for_manual_confirmation" or not args.execute:
        return
    try:
        typed = input("Type exactly " + repr(plan["confirmation_phrase"]) +
                      " to launch this app (or Enter to cancel): ")
    except (EOFError, KeyboardInterrupt):
        print("Cancelled. No app launch requested.")
        return
    if typed != plan["confirmation_phrase"]:
        print("Cancelled. Confirmation did not match.")
        return

    # Re-evaluate from disk and Windows right before calling OS. Reject if
    # approved registry or app identity changed after user saw the preview.
    latest = load_registry(args.registry)
    if latest is None:
        print("Blocked: approved registry disappeared.")
        return
    fresh = prepare_manual_open_app(args.app, latest, discover_start_apps())
    if fresh != plan:
        print("Blocked: app or registry changed since preview.")
        return
    outcome = launch_confirmed_manual_app(fresh, typed)
    print(json.dumps(outcome, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
