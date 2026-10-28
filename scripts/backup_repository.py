"""Create a verified Git-history backup. Requires only Python and Git."""
import argparse
import hashlib
import json
import subprocess
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path


def git(root, *args):
    return subprocess.check_output(
        ["git", "-C", str(root), *args], text=True, encoding="utf-8"
    ).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path,
                        help="Backup directory outside the repository")
    args = parser.parse_args()
    root = Path(git(Path(__file__).resolve().parent, "rev-parse", "--show-toplevel")).resolve()
    output = args.output.expanduser().resolve()
    if output == root or root in output.parents:
        parser.error("Choose an output directory outside the repository.")
    if git(root, "status", "--porcelain", "--untracked-files=all"):
        parser.error("Working tree is not clean. Review and commit changes first; untracked files are not backed up.")
    head = git(root, "rev-parse", "HEAD")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output.mkdir(parents=True, exist_ok=True)
    archive = output / ("voice-assistant-" + stamp + ".zip")
    with tempfile.TemporaryDirectory() as temp:
        bundle = Path(temp) / "repository.bundle"
        git(root, "bundle", "create", str(bundle), "--all", "HEAD")
        git(root, "bundle", "verify", str(bundle))
        metadata = {
            "created_utc": stamp, "head": head,
            "refs": git(root, "show-ref"),
            "bundle_sha256": hashlib.sha256(bundle.read_bytes()).hexdigest(),
            "scope": "Local Git refs and HEAD; no ignored files, datasets, model weights, Git LFS payloads or submodule repositories",
        }
        with zipfile.ZipFile(archive, "x", zipfile.ZIP_DEFLATED) as z:
            z.write(bundle, "repository.bundle")
            z.writestr("backup-metadata.json", json.dumps(metadata, indent=2) + "\n")
        with zipfile.ZipFile(archive) as z:
            if z.testzip() is not None:
                raise RuntimeError("Archive verification failed")
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    archive.with_suffix(".zip.sha256").write_text(digest + "  " + archive.name + "\n", encoding="utf-8")
    print("Backup:", archive)
    print("HEAD:", head)
    print("SHA256:", digest)


if __name__ == "__main__":
    main()
