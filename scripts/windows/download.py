"""Download a Voice Action Desktop 1.0.5 ZIP and verify it before use."""

import argparse
import hashlib
import os
import shutil
import tempfile
import urllib.request
from pathlib import Path

REPO = "Vantage-AILabs/Voice-Action-Desktop"
TAG = "windows-v1.0.5-offline"
PART = 1792 * 1024**2
BLOCK = 4 * 1024**2
PACKAGES = {
    "Lite": (
        2250569110,
        "9480704f4b5705627849c61f00468a2897e9ec8a631659f8e3ca7de6efea5bec",
    ),
    "Full": (
        11116575911,
        "297969d4d7283450203c59528a4dce15eac4694ab217dfd9b75bce576fa4950d",
    ),
}


def filename(edition):
    return f"VoiceActionDesktop-1.0.5-{edition}-x64.zip"


def pieces(edition):
    size = PACKAGES[edition][0]
    for start in range(0, size, PART):
        yield (
            f"{filename(edition)}.part{start // PART + 1:03d}",
            min(PART, size - start),
        )


def transfer(src, out, size, digest, total=None):
    while size:
        chunk = src.read(min(size, BLOCK))
        if not chunk:
            raise ValueError("Incomplete part")
        out.write(chunk)
        digest.update(chunk)
        if total is not None:
            total.update(chunk)
        size -= len(chunk)


def download(edition, folder):
    size, expected = PACKAGES[edition]
    dest = folder / filename(edition)
    if dest.exists():
        raise FileExistsError(f"Destination exists: {dest}")
    if shutil.disk_usage(folder).free < size:
        raise OSError("Insufficient free space")
    digest = hashlib.sha256()
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        target = Path(temp) / "download"
        with target.open("xb") as out:
            for name, amount in pieces(edition):
                print("Downloading", name, flush=True)
                with urllib.request.urlopen(
                    f"https://github.com/{REPO}/releases/download/{TAG}/{name}",
                    timeout=120,
                ) as src:
                    transfer(src, out, amount, digest)
                    if src.read(1):
                        raise ValueError("Oversized part")
        if digest.hexdigest() != expected:
            raise ValueError("SHA-256 mismatch")
        if os.name == "nt":
            target.rename(dest)
        else:
            os.link(target, dest)
    print("Verified:", dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("edition", choices=PACKAGES)
    try:
        download(parser.parse_args().edition, Path.cwd())
    except (OSError, ValueError) as exc:
        raise SystemExit(f"Download stopped: {exc}. Check the release page and retry.")
