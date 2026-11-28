"""Restore the completed Desktop text checkpoint without rerunning preparation."""
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import uuid
from collections import Counter
from datetime import datetime, timezone
from importlib.metadata import version, PackageNotFoundError
from pathlib import Path


def file_sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_folder(folder, expected_manifest):
    folder = Path(folder)
    assert file_sha(folder / "manifest.json") == expected_manifest
    manifest = json.loads((folder / "manifest.json").read_text())
    assert manifest
    for name, evidence in manifest.items():
        assert Path(name).name == name and not name.startswith(".")
        path = folder / name
        assert path.is_file() and not path.is_symlink(), name
        assert path.stat().st_size == evidence["bytes"], name
        assert file_sha(path) == evidence["sha256"], name
    return manifest


def recover(project, personal, previous_tts=None):
    project, personal = Path(project), Path(personal)
    assert project.is_dir() and personal.is_dir(), "Project or backup folder is missing."
    name = "desktop-critical-candidate-c442a262d54f"
    expected = "c442a262d54f1916ad67755d6d2fe0ee56612a9c56ecfa4cb6e4d6837ed08b3a"
    root = project / "01-datasets/processed/v001" / name
    backup = personal / "datasets/processed/v001" / name
    for folder in (root, backup):
        manifest = verify_folder(folder, expected)
        print("Checkpoint SHA-256 verified:", folder, flush=True)
    assert (root / "manifest.json").read_bytes() == (backup / "manifest.json").read_bytes()
    source = project / "01-datasets/processed/v001/desktop-text-draft-v1-acd9cc46e876/generator.py"
    if not source.is_file():
        source = personal / "datasets/processed/v001/desktop-text-draft-v1-acd9cc46e876/generator.py"
    code = source.read_bytes()
    assert hashlib.sha256(code).hexdigest() == "77cc63fec567919f580aa1e98c0f563742c26045fb6bbdcb80f816eb4a00346d"
    base = {"__name__": "desktop_draft_recovered", "__file__": str(source)}
    exec(compile(code.decode(), str(source), "exec"), base)
    summary = json.loads((root / "summary.json").read_text())
    queue = [json.loads(line) for line in (root / "preselected_review_200.jsonl").read_text().splitlines()]
    assert summary["records"] == summary["token_mask_rows"] == 12000
    assert summary["critical_target_tokens"] == 147179
    assert len(queue) == len({row["request_id"] for row in queue}) == 200
    partitions = dict(Counter(row["partition"] for row in queue))
    versions = {}
    for package in ("torch", "transformers", "peft", "accelerate"):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = None
    reusable_tts = False
    probe_tail = None
    if previous_tts and Path(previous_tts).is_file():
        try:
            probe = subprocess.run([str(previous_tts), "-c",
                "import json; from importlib.metadata import distribution; from kokoro import KModel,KPipeline; "
                "pins={'kokoro':'dfb907a02bba8152ca444717ca5d78747ccb4bec','misaki':'fba1236595f2d2bf21d414ba6e57d25256afada3'}; "
                "assert all(json.loads(distribution(n).read_text('direct_url.json'))['vcs_info']['commit_id']==p for n,p in pins.items()); print('PASS')"],
                env=dict(os.environ, USE_TF="0", USE_FLAX="0"), capture_output=True, text=True, timeout=45)
            reusable_tts = probe.returncode == 0
            probe_tail = (probe.stdout + probe.stderr)[-1500:] if not reusable_tts else None
        except (OSError, subprocess.TimeoutExpired) as error:
            probe_tail = str(error)

    report = {
        "stage": "desktop_session_recovery", "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "checkpoint": name, "manifest_sha256": expected, "files_verified_per_copy": len(manifest),
        "records": summary["records"], "token_mask_rows": summary["token_mask_rows"],
        "review_queue_partition_counts": partitions,
        "kokoro_review_requests": len(queue) - partitions.get("test", 0),
        "melo_test_review_requests": partitions.get("test", 0),
        "python": sys.version.split()[0], "current_parent_versions": versions,
        "previous_tts_environment_reusable": reusable_tts, "tts_probe_error_tail": probe_tail,
        "semantic_family_independence_certified": summary["semantic_family_independence_certified"],
        "training_ready": False, "preparation_rerun": False, "audio_generated": False,
    }
    with tempfile.TemporaryDirectory(prefix="desktop-recovery-receipt-") as temporary:
        package = Path(temporary) / "receipt"
        package.mkdir()
        (package / "recovery.json").write_bytes(base["encoded"](report))
        receipt_manifest = {"recovery.json": {"sha256": file_sha(package / "recovery.json"), "bytes": (package / "recovery.json").stat().st_size}}
        (package / "manifest.json").write_bytes(base["encoded"](receipt_manifest))
        identity = "desktop-session-recovery-" + uuid.uuid4().hex[:12]
        for destination in (project / "02-experiments/asr" / identity, personal / "experiments/asr" / identity):
            base["copy_verified"](package, destination)
            print("Recovery receipt saved and SHA-256 checked:", destination)
    print(json.dumps(report, indent=2))
    print("Desktop checkpoint restored: PASS")
    return {"base": base, "file_sha": file_sha, "DESKTOP_ANNOTATED_ROOT": root,
            "DESKTOP_CANDIDATE_ROOT": project / "01-datasets/processed/v001/desktop-12000-text-candidate-a2c2f1e4f6c0",
            "REVISED_ROOT": project / "01-datasets/processed/v001/desktop-text-draft-v2-2e3d0cd0b3f0",
            "DESKTOP_REVIEW_ROWS": queue, "DESKTOP_RECOVERY_REPORT": report}


if __name__ == "__main__":
    RECOVERED_STATE = recover(PROJECT, PERSONAL, PREVIOUS_TTS_PYTHON)
