"""Stage the frozen selection audio on CPU for a later bounded GPU run."""
from hashlib import sha256
import json
from pathlib import Path
import shutil
import tarfile
import tempfile
from zipfile import ZipFile, ZipInfo, ZIP_STORED

MANIFEST = "slurp-dev-baseline-v1.json"
MANIFEST_SHA = "a2738febfc06ceb96c7b8bea7ca4ba0273f520e9c8179117b28b9d973ff3479c"
ARCHIVE_SHA = "7f8fdd5e58960d22d2d0557612a407dd57bfa6188776f2d4fd47926a68b18dd5"
BUNDLE = "slurp-dev-baseline-a2738febfc06.zip"


def digest(path):
    with path.open("rb") as handle:
        checksum = sha256()
        for chunk in iter(lambda: handle.read(8 * 1024**2), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def stage(project, personal):
    plan_path = project / "00-admin" / MANIFEST
    plan = plan_path.read_bytes()
    if sha256(plan).hexdigest() != MANIFEST_SHA:
        raise ValueError("Frozen selection manifest SHA-256 mismatch")
    filenames = [row["filename"] for row in json.loads(plan)["selection_subset"]]
    wanted = set(filenames)
    if len(wanted) != 115 or len(filenames) != 115:
        raise ValueError("Unexpected selection size or duplicate filenames")

    archive = project / "01-datasets/raw/v001/slurp-audio-4274930/slurp_real.tar.gz"
    with tempfile.TemporaryDirectory(dir="/content") as work:
        work = Path(work)
        local_archive = work / archive.name
        print("Copying and verifying the existing SLURP archive...", flush=True)
        shutil.copyfile(archive, local_archive)
        if digest(local_archive) != ARCHIVE_SHA:
            raise ValueError("SLURP archive SHA-256 mismatch")

        bundle_path = work / BUNDLE
        seen = {}
        print("Scanning the archive for 115 selected FLAC files...", flush=True)
        with ZipFile(bundle_path, "w", compression=ZIP_STORED) as bundle:
            bundle.writestr(ZipInfo(MANIFEST), plan)
            with tarfile.open(local_archive, "r|gz") as stream:
                for entry in stream:
                    name = Path(entry.name).name
                    if name not in wanted:
                        continue
                    if not entry.isfile() or name in seen or not 0 < entry.size <= 4 * 1024**2:
                        raise ValueError(f"Invalid or duplicate selected archive entry: {entry.name}")
                    with stream.extractfile(entry) as handle:
                        payload = handle.read()
                    if not payload.startswith(b"fLaC") or len(payload) != entry.size:
                        raise ValueError(f"Invalid FLAC: {name}")
                    bundle.writestr(ZipInfo("audio/" + name), payload)
                    seen[name] = sha256(payload).hexdigest()
            if seen.keys() != wanted:
                raise ValueError(f"Missing selected audio: {sorted(wanted - seen.keys())}")
            bundle.writestr(ZipInfo("audio_sha256.json"), json.dumps(seen, sort_keys=True))
        checksum = digest(bundle_path)
        for root in (project / "02-experiments/asr", personal / "experiments/asr"):
            if not root.is_dir():
                raise FileNotFoundError(root)
            destination = root / BUNDLE
            if not destination.exists():
                with tempfile.NamedTemporaryFile(dir=root, prefix=".slurp-baseline-", delete=False) as temp:
                    staged = Path(temp.name)
                try:
                    shutil.copyfile(bundle_path, staged)
                    if digest(staged) != checksum:
                        raise ValueError(f"Staged bundle differs: {staged}")
                    staged.replace(destination)
                finally:
                    staged.unlink(missing_ok=True)
            if digest(destination) != checksum:
                raise ValueError(f"Bundle differs from expected bytes: {destination}")
            print("Bundle verified:", destination, flush=True)
        print("Audio clips:", len(seen))
        print("Bundle SHA-256:", checksum)


if __name__ == "__main__":
    drive = Path("/content/drive/MyDrive")
    stage(drive / "Whisper-Powered-Voice-to-Action-Desktop-Assistant",
          drive / "Voice-Assistant-Personal-Backups")
