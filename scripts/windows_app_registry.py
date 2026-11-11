"""Explicitly approve Windows Start-app candidates, without launching apps."""
import argparse
from pathlib import Path
from src.integration.windows_apps import (
    build_registry, discover_start_apps, load_registry, save_registry,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--list", action="store_true")
    mode.add_argument("--approve", nargs="+", metavar="NAME")
    mode.add_argument("--refresh", action="store_true")
    mode.add_argument("--revoke", nargs="+", metavar="NAME")
    parser.add_argument("--alias", action="append", default=[], metavar="NAME=PHRASE")
    parser.add_argument("--registry", type=Path,
                        default=Path("artifacts/local/registry/windows_apps.json"))
    args = parser.parse_args()
    if args.alias and not args.approve:
        parser.error("--alias requires --approve")
    inventory = discover_start_apps()
    if args.list:
        for app in inventory:
            print(app["Name"] + "\t" + app["AppID"])
        print(f"Discovered {len(inventory)} entries; none auto-approved.")
        return
    previous = load_registry(args.registry)
    if (args.refresh or args.revoke) and previous is None:
        parser.error("No approved registry found. Use --approve first.")
    aliases = {}
    for spec in args.alias:
        name, sep, phrase = spec.partition("=")
        if not sep or not name.strip() or not phrase.strip():
            parser.error("Use --alias NAME=PHRASE")
        aliases.setdefault(name.strip().casefold(), []).append(phrase.strip())
    registry = build_registry(
        inventory, previous=previous, approve_names=args.approve,
        custom_aliases=aliases, revoke_names=args.revoke,
    )
    save_registry(registry, args.registry)
    print(f"Approved apps: {len(registry['entities'])}")
    print(f"Workspace version: {registry['workspace_version']}")
    print(f"Local registry: {args.registry.resolve()}")
    print("Read-only discovery and explicit approval; no app execution authorized.")


if __name__ == "__main__":
    main()
