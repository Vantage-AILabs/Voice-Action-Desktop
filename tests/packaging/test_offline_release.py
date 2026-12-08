from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import zipfile

import pytest


SPEC = spec_from_file_location("release_inputs",
    Path(__file__).parents[2] / "packaging/windows/offline/release_inputs.py")
release = module_from_spec(SPEC)
SPEC.loader.exec_module(release)


def test_split_setup_zip_has_flat_members_and_integrity_receipt(tmp_path):
    build = tmp_path / "inno"
    build.mkdir()
    names = ["Setup.exe", "Setup-1a.bin", "Setup-1b.bin"]
    for name in names:
        (build / name).write_bytes(name.encode())
    target = tmp_path / "setup.zip"
    release.archive(build, target)
    with zipfile.ZipFile(target) as package:
        assert package.testzip() is None and package.namelist() == names
    assert target.with_suffix(".zip.sha256").read_text().split()[0] == release.digest(target)


def test_missing_split_data_prevents_packaging(tmp_path):
    (tmp_path / "Setup.exe").touch()
    with pytest.raises(ValueError, match="split data files"):
        release.archive(tmp_path, tmp_path / "setup.zip")


def test_owned_manifests_are_independent_and_fail_on_tampering(tmp_path):
    cpu, qwen = tmp_path / "Product", tmp_path / "QwenPack"
    for root, manifest in ((cpu, "cpu-payload-manifest.json"), (qwen, "qwen-payload-manifest.json")):
        root.mkdir()
        (root / "data.bin").write_bytes(root.name.encode())
        release.seal(root, manifest)
        assert release.verify_manifest(root, manifest)["verified_files"] == 1
    assert not (cpu / "qwen-payload-manifest.json").exists()
    assert not (qwen / "cpu-payload-manifest.json").exists()
    (qwen / "data.bin").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="manifest mismatch"):
        release.verify_manifest(qwen, "qwen-payload-manifest.json")
    assert release.verify_manifest(cpu, "cpu-payload-manifest.json")["verified_files"] == 1
    (cpu / "unexpected.bin").touch()
    with pytest.raises(ValueError, match="Unexpected payload inventory"):
        release.verify_manifest(cpu, "cpu-payload-manifest.json")


def test_runtime_locks_differ_only_for_cuda_variant():
    folder = Path(SPEC.origin).parent
    cpu = set((folder / "windows-x64-cpu.lock").read_text().splitlines())
    cuda = set((folder / "windows-x64-cuda.lock").read_text().splitlines())
    assert cpu - cuda == {"torch==2.10.0+cpu"}
    assert cuda - cpu == {"torch==2.10.0+cu128", "bitsandbytes==0.50.2"}


def test_original_model_archive_hash_must_match(tmp_path):
    candidate = tmp_path / "export.zip"
    with zipfile.ZipFile(candidate, "w") as archive:
        archive.writestr("release/export-metadata.json", "{}")
        archive.writestr("release/model.bin", "weights")
    with pytest.raises(ValueError, match="Archive identity mismatch"):
        release.verified_members(candidate, "0" * 64, "export-metadata.json")
    receipt = release.verified_members(candidate, release.digest(candidate), "export-metadata.json")
    assert set(receipt) == {"export-metadata.json", "model.bin"}


def test_wheelhouse_rejects_wrong_cached_bytes(tmp_path):
    import json
    import subprocess
    import sys

    helper = Path(SPEC.origin).with_name("wheelhouse.py")
    cache = tmp_path / "cache"
    cache.mkdir()
    name = "fixturewheel-1.0-py3-none-any.whl"
    wheel = cache / name
    wheel.write_bytes(b"approved wheel fixture")
    lock = tmp_path / "versions.lock"
    lock.write_text("fixturewheel==1.0\n")
    index = tmp_path / "index.json"
    index.write_text(json.dumps([{"package": "fixturewheel", "version": "1.0", "file": name,
                                 "sha256": release.digest(wheel), "url": "https://files.pythonhosted.org/" + name}]))
    result = tmp_path / "actual.json"
    common = [sys.executable, str(helper), str(lock), str(tmp_path / "out"), str(result),
              "--offline", "--index-receipt", str(index), str(cache)]
    subprocess.run(common, check=True)
    assert release.digest(wheel) in result.with_suffix(".lock").read_text()
    wheel.write_bytes(b"substituted")
    failed = subprocess.run(common, capture_output=True, text=True)
    assert failed.returncode and "Unavailable local wheels: fixturewheel" in failed.stderr
