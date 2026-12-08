"""Resolve exact locked Windows wheels, reuse local caches, and generate hash locks."""
import argparse
import hashlib
import json
import re
from pathlib import Path
import shutil
import subprocess
import sys

from packaging.tags import sys_tags
from packaging.utils import canonicalize_name, parse_wheel_filename
from packaging.version import Version


def select(path, wanted, tags):
    try:
        name, version, _, wheel_tags = parse_wheel_filename(path.name)
    except ValueError:
        return False
    return name in wanted and version == wanted[name] and bool(tags.intersection(wheel_tags))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lock", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--index-receipt", type=Path, required=True)
    parser.add_argument("cache", type=Path, nargs="*")
    args = parser.parse_intermixed_args()
    tags = set(sys_tags())
    wanted = {canonicalize_name(k): Version(v) for k, v in
              (line.split("==", 1) for line in args.lock.read_text().splitlines() if line)}
    frozen = {row["package"]: row for row in json.loads(args.index_receipt.read_text(encoding="utf-8"))}
    if frozen.keys() != wanted.keys() or any(
            row["version"] != str(wanted[name]) or not re.fullmatch("[a-f0-9]{64}", row["sha256"])
            or Path(row["file"]).name != row["file"]
            or not row["url"].startswith(("https://files.pythonhosted.org/", "https://download.pytorch.org/", "https://download-r2.pytorch.org/"))
            or not select(Path(row["file"]), {name: wanted[name]}, tags)
            for name, row in frozen.items()):
        raise ValueError("Wheel index receipt does not match the target interpreter and version lock")

    def file_hash(file):
        with file.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()

    args.output.mkdir(parents=True, exist_ok=True)
    selected = {}
    provenance = {}
    for root in args.cache:
        if not root.is_dir():
            continue
        for file in sorted(root.rglob("*.whl")):
            if select(file, wanted, tags):
                name = parse_wheel_filename(file.name)[0]
                row = frozen[name]
                if name not in selected and file.name == row["file"] and file_hash(file) == row["sha256"]:
                    target = args.output / file.name
                    shutil.copyfile(file, target)
                    selected[name] = target
                    provenance[name] = str(file)
    missing = sorted(wanted.keys() - selected.keys())
    if missing and args.offline:
        parser.error("Unavailable local wheels: " + ", ".join(missing))
    for name in missing:
        row = frozen[name]
        subprocess.run([sys.executable, "-m", "pip", "--isolated", "download", "--no-deps",
                        "--only-binary=:all:", "--dest", str(args.output),
                        row["url"] + "#sha256=" + row["sha256"]], check=True)
        selected[name] = args.output / row["file"]
        provenance[name] = row["url"]
    receipt = []
    lines = []
    for name, version in sorted(wanted.items()):
        file = selected[name]
        digest = file_hash(file)
        if digest != frozen[name]["sha256"]:
            raise ValueError(f"Downloaded or cached wheel hash mismatch: {file.name}")
        receipt.append({"package": name, "version": str(version), "file": file.name,
                        "size": file.stat().st_size, "sha256": digest, "source": provenance[name]})
        lines.append(f"{name}=={version} --hash=sha256:{digest}")
    args.receipt.with_suffix(".lock").write_text("\n".join(lines) + "\n", encoding="utf-8")
    args.receipt.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
