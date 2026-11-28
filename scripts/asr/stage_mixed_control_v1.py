"""Stage the frozen mixed-control audio once, without GPU."""
from collections import defaultdict
from hashlib import file_digest, sha256
import json
from pathlib import Path
import shutil
import tarfile
import tempfile
from zipfile import ZipFile, ZipInfo

PLAN_NAME = "mixed-control-seed17-plan-5ad4ce0ca6fc.json"
PLAN_SHA = "5ad4ce0ca6fcfd681711e0549147705ef684a1341e8e209bf0775cafb272c37b"
ARCHIVE_SHA = "7f8fdd5e58960d22d2d0557612a407dd57bfa6188776f2d4fd47926a68b18dd5"
REPLAY_SHA = "7896981041fe0ac6ab11cae41a2b7aad9e4f46aa0acb0f9b8a558367343b8d1a"
AUG_SHA = "986615f3211e460ac54334d70859c958926214000126f50ccb13acc5e0c36afc"


def digest(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def verified_copy(source, target, checksum):
    if not target.exists():
        with tempfile.NamedTemporaryFile(dir=target.parent, prefix=".mixed-", delete=False) as handle:
            pending = Path(handle.name)
        try:
            shutil.copyfile(source, pending)
            if digest(pending) != checksum:
                raise ValueError(f"Staged copy SHA-256 mismatch: {target}")
            pending.replace(target)
        finally:
            pending.unlink(missing_ok=True)
    if digest(target) != checksum:
        raise ValueError(f"SHA-256 mismatch: {target}")


def stage(project, backup):
    destinations = (project / "02-experiments/asr", backup / "experiments/asr")
    plan_bytes = (destinations[0] / PLAN_NAME).read_bytes()
    plan_hash = sha256(plan_bytes).hexdigest()
    if plan_hash != PLAN_SHA or digest(destinations[1] / PLAN_NAME) != plan_hash:
        raise ValueError("Frozen plan SHA-256 mismatch")
    plan = json.loads(plan_bytes)
    sources = plan["sources"]
    if {key: len(rows) for key, rows in sources.items()} != {
        "slurp": 16800, "desktop": 4800, "librispeech": 2000
    }:
        raise ValueError("Unexpected unique sample counts")

    processed = project / "01-datasets/processed/v001"
    archive = project / "01-datasets/raw/v001/slurp-audio-4274930/slurp_real.tar.gz"
    replay = processed / "librispeech-replay-v1.zip"
    augmentation = processed / "slr28-train-augmentation-v1.zip"
    for path, expected in ((replay, REPLAY_SHA), (augmentation, AUG_SHA)):
        if digest(path) != expected:
            raise ValueError(f"Source bundle SHA-256 mismatch: {path}")

    with tempfile.TemporaryDirectory(prefix="mixed-stage-", dir="/content") as work:
        work = Path(work)
        if shutil.disk_usage(work).free < 8 * 1024**3:
            raise OSError("Need at least 8 GiB of local free space")
        print("Copying and verifying the existing SLURP archive...", flush=True)
        cached_archive = work / archive.name
        verified_copy(archive, cached_archive, ARCHIVE_SHA)
        cache = work / "mixed-audio.zip"
        index = {key: {} for key in ("slurp", "desktop", "librispeech", "augmentation")}

        with ZipFile(cache, "w") as output:
            def add(kind, key, payload, expected=None):
                checksum = sha256(payload).hexdigest()
                if key in index[kind] or (expected and checksum != expected):
                    raise ValueError(f"Duplicate or invalid audio: {kind}/{key}")
                member = f"{kind}/{len(index[kind]):05d}"
                output.writestr(ZipInfo(member), payload)
                index[kind][key] = {"member": member, "sha256": checksum}

            slurp_paths = {row["audio_path"]: key for key, row in sources["slurp"].items()}
            if len(slurp_paths) != len(sources["slurp"]):
                raise ValueError("Duplicate SLURP archive member")
            with tarfile.open(cached_archive, "r|gz") as source:
                for entry in source:
                    key = slurp_paths.get(entry.name.removeprefix("./"))
                    if key is None:
                        continue
                    if not entry.isfile() or not 0 < entry.size <= 4 * 1024**2:
                        raise ValueError(f"Invalid SLURP archive entry: {entry.name}")
                    with source.extractfile(entry) as handle:
                        payload = handle.read()
                    if len(payload) != entry.size or not payload.startswith(b"fLaC"):
                        raise ValueError(f"Invalid SLURP FLAC: {key}")
                    add("slurp", key, payload)
                    if len(index["slurp"]) % 4000 == 0:
                        print("SLURP audio staged:", len(index["slurp"]), flush=True)
            if index["slurp"].keys() != sources["slurp"].keys():
                raise ValueError("Missing scheduled SLURP audio")

            shards = defaultdict(list)
            for key, row in sources["desktop"].items():
                if row["shard"] is None:
                    add("desktop", key, (project / row["audio_path"]).read_bytes(),
                        row["audio_sha256"])
                else:
                    shards[row["shard"]].append((key, row))
            for number, (path, items) in enumerate(sorted(shards.items()), 1):
                with ZipFile(project / path) as shard:
                    members = {Path(name).name: name for name in shard.namelist()}
                    for key, row in items:
                        payload = shard.read(members[row["audio_path"]])
                        add("desktop", key, payload, row["audio_sha256"])
                if number % 50 == 0:
                    print("Desktop shards read:", number, "/", len(shards), flush=True)

            with ZipFile(replay) as source:
                for key, row in sources["librispeech"].items():
                    add("librispeech", key, source.read(row["audio_path"]), row["audio_sha256"])
            with ZipFile(augmentation) as source:
                for key, row in plan["augmentation_assets"].items():
                    add("augmentation", key, source.read(key), row["sha256"])
            output.writestr(ZipInfo("manifest.json"), json.dumps({
                "plan_sha256": plan_hash, "index": index
            }, sort_keys=True, separators=(",", ":")))

        checksum = digest(cache)
        name = f"mixed-control-seed17-audio-{checksum[:12]}.zip"
        for folder in destinations:
            path = folder / name
            verified_copy(cache, path, checksum)
            print("Training audio cache verified:", path, flush=True)
        print("Cached entries:", {key: len(rows) for key, rows in index.items()})
        print("Training audio cache SHA-256:", checksum)


if __name__ == "__main__":
    root = Path("/content/drive/MyDrive")
    stage(root / "Whisper-Powered-Voice-to-Action-Desktop-Assistant",
          root / "Voice-Assistant-Personal-Backups")
