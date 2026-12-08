"""Stage validated inference assets, validate dependencies and seal the installer."""
import argparse
import hashlib
import json
import platform
from pathlib import Path, PurePosixPath
import shutil
import struct
import sys
import zipfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent if HERE.name == "acceptance" else HERE.parents[2]
if (ROOT / "schemas/action_proposal.schema.json").is_file() and HERE.name != "acceptance":
    sys.path.insert(0, str(ROOT))

CONTROL_ARCHIVE_SHA = "919c8ee07873dd08aac843d3640af76a7de739020563010b568468f202837a44"
QWEN_ADAPTER_SHA = "9955a8107e0bd5920201566ee2f9806f0f8db11cb6f40333a5886ccd698ce462"
QWEN_REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"
T36_SHA = "c341957e399308090d15c5b5d6f2b4eefcc63121e9253eed490332290a78cd9c"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def copy_tree(source, target, keep):
    for item in sorted(source.rglob("*")):
        relative = item.relative_to(source)
        if not keep(relative) or not item.is_file():
            continue
        if item.is_symlink() or not item.resolve().is_relative_to(source.resolve()):
            raise ValueError(f"Linked release file: {relative}")
        output = target / relative
        output.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(item, output)


def verified_members(archive, expected, marker):
    if digest(archive) != expected:
        raise ValueError(f"Archive identity mismatch: {archive.name}")
    with zipfile.ZipFile(archive) as source:
        roots = [PurePosixPath(n).parent for n in source.namelist() if PurePosixPath(n).name == marker]
        if len(roots) != 1:
            raise ValueError(f"Expected one {marker} in the validated archive")
        members = {}
        for item in source.infolist():
            path = PurePosixPath(item.filename)
            if item.is_dir() or not path.is_relative_to(roots[0]):
                continue
            name = path.relative_to(roots[0]).as_posix()
            if name in members or path.is_absolute() or ".." in path.parts or ":" in name or "\\" in name:
                raise ValueError("Unsafe or duplicate archive member")
            with source.open(item) as stream:
                members[name] = hashlib.file_digest(stream, "sha256").hexdigest()
        return members


def require_members(target, members):
    for name, expected in members.items():
        if digest(target / name) != expected:
            raise ValueError(f"Staged file differs from the authenticated archive: {name}")


def stage_cpu(stage, models, control_archive):
    from src.desktop_app.models import R2_SHA, inspect_release

    control_members = verified_members(control_archive, CONTROL_ARCHIVE_SHA, "export-metadata.json")
    for folder in ("src/desktop_app", "src/nlu", "src/resolver", "src/integration",
                   "src/policy", "src/shared", "src/executor", "src/verifier", "src/integration/v33"):
        copy_tree(ROOT / folder, stage / folder, lambda p: len(p.parts) == 1 and p.suffix == ".py")
    for name in ("configs/nlu/schema.json", "schemas/action_proposal.schema.json",
                 "schemas/feature_schema.json", "configs/desktop_app/model_sources.json",
                 "configs/desktop_app/future_training_manifest.json"):
        dest = stage / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, dest)

    acceptance = stage / "acceptance"
    acceptance.mkdir()
    for name in ("native_acceptance.py", "release_inputs.py"):
        shutil.copyfile(Path(__file__).with_name(name), acceptance / name)

    staged_whisper = stage / "models/whisper"
    with zipfile.ZipFile(control_archive) as source:
        meta_name = next(n for n in source.namelist() if PurePosixPath(n).name == "export-metadata.json")
        prefix = PurePosixPath(meta_name).parent
        metadata = json.loads(source.read(meta_name).decode("utf-8-sig"))
        if (metadata["identity"]["selected_step"] != 750 or metadata.get("adapter_merge_checks") != "passed"
                or metadata.get("ct2_fixture_checks") != "passed"):
            raise ValueError("Whisper export identity does not match the validated Control750 release")
        hashes = metadata["model_files"]
        if not {"model.bin", "config.json"} <= hashes.keys():
            raise ValueError("Whisper export manifest is incomplete")
        names = set(hashes) | {"export-metadata.json"}
        names.update({"tokenizer.json", "preprocessor_config.json", "vocabulary.json"} & control_members.keys())
        for name in sorted(names):
            if name not in control_members or (name in hashes and hashes[name] != control_members[name]):
                raise ValueError(f"Control750 manifest file mismatch: {name}")
            destination = staged_whisper / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            with source.open((prefix / name).as_posix()) as member, destination.open("xb") as stream:
                shutil.copyfileobj(member, stream)
    require_members(staged_whisper, {name: control_members[name] for name in names})
    (stage / "cpu-model-provenance.json").write_text(json.dumps(
        {"control750_archive_sha256": CONTROL_ARCHIVE_SHA, "control750_files": {name: control_members[name] for name in names},
         "t36_weights_sha256": T36_SHA, "verifier_r2_weights_sha256": R2_SHA}, indent=2), encoding="utf-8")

    t36 = models / "distilbert"
    if digest(t36 / "model/model.pt") != T36_SHA:
        raise ValueError("DistilBERT weights do not match T36-B")
    copy_tree(t36, stage / "models/distilbert", lambda p: p.as_posix() in {
        "MODEL_MANIFEST.json", "portable_inference.py", "schema.json", "model/config.json", "model/model.pt"}
              or (p.parts[0] == "tokenizer" and p.suffix in {".json", ".txt"}))
    r2 = models / "verifier"
    if inspect_release("verifier", {"path": str(r2)}).get("model_sha256") != R2_SHA:
        raise ValueError("Verifier weights do not match R2")
    copy_tree(r2, stage / "models/verifier", lambda p: p.as_posix() in {
        "model.safetensors", "FINAL_REPORT.json", "TRAINING_COMPLETE.json", "TWO_HEAD_RELOAD_VERIFIED.json",
        "SYNTHETIC_CALIBRATION_ONLY.json", "encoder_config/config.json"}
              or (p.parts[0] == "tokenizer" and p.suffix in {".json", ".txt"}))


def file_matches_hub_id(path, identifier):
    if len(identifier) == 64:
        return digest(path) == identifier
    if len(identifier) == 40:
        sha = hashlib.sha1(usedforsecurity=False)
        sha.update(f"blob {path.stat().st_size}\0".encode())
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                sha.update(block)
        return sha.hexdigest() == identifier
    return False


def stage_qwen(stage, selection, adapter_archive):
    from src.desktop_app.models import inspect_release

    data = json.loads(selection.read_text(encoding="utf-8-sig"))
    if data.get("base_revision") != QWEN_REVISION or data.get("adapter_archive_sha256") != QWEN_ADAPTER_SHA:
        raise ValueError("Unexpected Qwen revision or adapter in validation selection")
    spec = data["qwen"]
    if not (Path(spec["base_path"]) / "config.json").is_file():
        from huggingface_hub import snapshot_download
        spec = {**spec, "base_path": snapshot_download(
            "Qwen/Qwen3-4B-Instruct-2507", revision=QWEN_REVISION, local_files_only=True)}
    if not inspect_release("qwen", spec)["ready_to_load"]:
        raise ValueError("Qwen files are incomplete")
    adapter = stage / "models/qwen/adapter"
    base = stage / "models/qwen/base"
    def keep(path):
        return len(path.parts) == 1 and path.suffix in {".json", ".safetensors", ".txt", ".jinja"}
    copy_tree(Path(spec["path"]), adapter, keep)
    adapter_members = verified_members(adapter_archive, QWEN_ADAPTER_SHA, "adapter_config.json")
    require_members(adapter, {name: adapter_members[name] for name in
                             (p.name for p in adapter.iterdir() if p.is_file())})
    source = Path(spec["base_path"])
    base.mkdir(parents=True)
    base_receipt = {}
    for file in source.iterdir():
        if not file.is_file() or not keep(Path(file.name)):
            continue
        if source.name == QWEN_REVISION and source.parent.name == "snapshots" and file.is_symlink():
            if not file.resolve().is_relative_to(source.parent.parent / "blobs"):
                raise ValueError("Unexpected Qwen cache link target")
            identifier = file.resolve().name
        else:
            metadata = source / ".cache/huggingface/download" / (file.name + ".metadata")
            lines = metadata.read_text(encoding="utf-8").splitlines()
            if len(lines) < 2 or lines[0] != QWEN_REVISION:
                raise ValueError(f"Qwen file is not bound to the selected revision: {file.name}")
            identifier = lines[1].strip('"')
        target = base / file.name
        shutil.copyfile(file, target)
        if not file_matches_hub_id(target, identifier):
            raise ValueError(f"Qwen cached blob identity mismatch: {file.name}")
        base_receipt[file.name] = identifier
    staged = {"path": str(adapter), "base_path": str(base), "device": "cuda"}
    if not inspect_release("qwen", staged)["ready_to_load"]:
        raise ValueError("Qwen staged payload is incomplete")
    shutil.copyfile(Path(__file__).with_name("qwen_launch.py"), stage / "qwen_launch.py")
    (stage / "qwen-model-provenance.json").write_text(json.dumps(
        {"base_revision": QWEN_REVISION, "adapter_archive_sha256": QWEN_ADAPTER_SHA,
         "hub_blob_ids": base_receipt}, indent=2), encoding="utf-8")


def verify_runtime(site_packages, lock):
    from importlib import import_module, metadata
    from packaging.requirements import Requirement
    from packaging.utils import canonicalize_name
    from packaging.version import Version

    if sys.platform != "win32" or sys.version_info[:3] != (3, 11, 9) or struct.calcsize("P") != 8:
        raise ValueError("Expected Windows CPython 3.11.9 x64")
    if platform.machine().upper() not in {"AMD64", "X86_64"}:
        raise ValueError("Expected an x64 interpreter")
    actual = {canonicalize_name(d.metadata["Name"]): d for d in metadata.distributions(path=[str(site_packages)])}
    expected = {canonicalize_name(k): Version(v) for k, v in
                (line.split("==") for line in lock.read_text().splitlines() if line.strip())}
    if actual.keys() != expected.keys():
        raise ValueError(f"Wheel inventory mismatch: missing {expected.keys() - actual.keys()}; extra {actual.keys() - expected.keys()}")
    for name, dist in actual.items():
        if Version(dist.version) != expected[name]:
            raise ValueError(f"{name} version {dist.version} does not match {expected[name]}")
        for raw in dist.requires or ():
            dep = Requirement(raw)
            if dep.marker and not dep.marker.evaluate({"extra": ""}):
                continue
            installed = actual.get(canonicalize_name(dep.name))
            if not installed or not dep.specifier.contains(installed.version):
                raise ValueError(f"{name} needs {dep}")
    for module in ("torch", "ctranslate2", "faster_whisper", "transformers", "peft", "accelerate",
                   "safetensors", "PySide6.QtWidgets", "PySide6.QtNetwork", "sounddevice"):
        import_module(module)
    import torch
    cuda = "cuda" in lock.stem
    if torch.version.cuda != ("12.8" if cuda else None):
        raise ValueError(f"Unexpected Torch build: {torch.version.cuda}")
    if cuda:
        import_module("bitsandbytes")


def seal(stage, name):
    receipt = {p.relative_to(stage).as_posix(): digest(p) for p in sorted(stage.rglob("*"))
               if p.is_file() and "__pycache__" not in p.parts}
    (stage / name).write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")


def verify_manifest(root, name):
    manifest = root / name
    records = json.loads(manifest.read_text(encoding="utf-8"))
    if not records:
        raise ValueError("Empty payload manifest")
    for index, (relative, expected) in enumerate(records.items(), 1):
        path = root / relative
        if index % 2000 == 0 or (path.is_file() and path.stat().st_size >= 128 * 1024**2):
            print(f"Verifying {index}/{len(records)}: {relative}", flush=True)
        if not path.resolve().is_relative_to(root.resolve()) or digest(path) != expected:
            raise ValueError(f"Payload manifest mismatch: {relative}")
    actual = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()
              and p != manifest and p.relative_to(root).parts[0] != "uninstall"}
    if actual != records.keys():
        raise ValueError(f"Unexpected payload inventory: {actual ^ records.keys()}")
    return {"file": str(manifest), "sha256": digest(manifest), "verified_files": len(records)}


def archive(source, output):
    setup = source / "Setup.exe"
    volumes = sorted(source.glob("Setup-*.bin"))
    if not setup.is_file() or not volumes:
        raise ValueError("Inno Setup executable or split data files are missing")
    with zipfile.ZipFile(output, "x", compression=zipfile.ZIP_STORED, allowZip64=True) as package:
        for path in [setup, *volumes]:
            info = zipfile.ZipInfo(path.name, (2026, 1, 1, 0, 0, 0))
            info.file_size = path.stat().st_size
            with path.open("rb") as stream, package.open(info, "w") as member:
                shutil.copyfileobj(stream, member, length=4 * 1024 * 1024)
    with zipfile.ZipFile(output) as package:
        if bad := package.testzip():
            raise ValueError(f"Installer CRC failed: {bad}")
    output.with_suffix(".zip.sha256").write_text(f"{digest(output)}  {output.name}\n", encoding="ascii")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("stage_cpu", "stage_qwen", "verify_runtime", "seal", "archive", "verify_manifest"))
    parser.add_argument("directory", type=Path)
    parser.add_argument("value")
    parser.add_argument("provenance_archive", type=Path, nargs="?")
    args = parser.parse_args()
    value = args.value if args.action in {"seal", "verify_manifest"} else Path(args.value)
    if args.action in {"stage_cpu", "stage_qwen"}:
        if not args.provenance_archive:
            parser.error("The original model archive is needed to authenticate staged files")
        globals()[args.action](args.directory, value, args.provenance_archive)
    else:
        result = globals()[args.action](args.directory, value)
        if result is not None:
            print(json.dumps(result))
