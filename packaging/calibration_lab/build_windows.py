"""Build a compact independent Calibration Lab Windows EXE/ZIP.

The EXE bundles only Tk/std-lib controller; research code runs with the
user's existing Python 3.11 environment. No model weights, desktop approvals,
real data, training outputs or private settings are ever embedded.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import uuid
import zipfile

ROOT = Path(__file__).resolve().parents[2]
MODULES = (
    "src/nlu", "src/resolver", "src/integration", "src/policy",
    "src/shared", "src/verifier", "v33_integration",
)
DATA = (
    "scripts/calibration_lab.py",
    "scripts/calibration_lab_batch.py",
    "scripts/calibration_lab_suites.py",
    "scripts/calibration_lab_oracle.py",
    "scripts/verifier_candidate_queue.py",
    "scripts/t36_hard_negative_data.py",
    "scripts/t36_targeted_retrain.py",
    "docs/T36_TARGETED_RETRAIN.md",
    "scripts/calibration_lab_gui.py",
    "configs/calibration_lab/cases.jsonl",
    "configs/calibration_lab/registry.json",
    "configs/calibration_lab/local_config.example.json",
    "configs/nlu/schema.json",
    "schemas/action_proposal.schema.json",
    "schemas/feature_schema.json",
    "docs/V2_CALIBRATION_LAB.md",
    "docs/CALIBRATION_LAB_GUI.md",
    "START_CALIBRATION_LAB.cmd",
)
OTHER = ("src/__init__.py", "scripts/__init__.py")


def stage(destination: Path, launcher: Path):
    if destination.exists():
        raise FileExistsError("Output directory must be new")
    for relative in (*DATA, *OTHER):
        source = ROOT / relative
        if not source.is_file():
            if relative in OTHER:
                # Namespace packages work without an __init__.py.
                continue
            raise FileNotFoundError(str(source))
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    for folder in MODULES:
        for source in (ROOT / folder).rglob("*.py"):
            if source.is_symlink():
                raise ValueError("Symlinked source forbidden")
            target = destination / source.relative_to(ROOT)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
    shutil.copy2(launcher, destination / "VoiceAssistantCalibrationLab.exe")
    paths = {str(file.relative_to(destination)).replace("\\", "/"):
             hashlib.sha256(file.read_bytes()).hexdigest()
             for file in destination.rglob("*") if file.is_file()}
    (destination / "bundle-manifest.json").write_text(
        __import__("json").dumps({
            "format": "voice-assistant-calibration-lab-v1",
            "execution_authorized": False,
            "contains_model_weights": False,
            "includes_python_model_runtime": False,
            "requires_existing_python_311_for_benchmarks": True,
            "files": paths,
        }, indent=2) + "\n", encoding="utf-8")


def archive(destination):
    path = destination.with_suffix(".zip")
    if path.exists():
        raise FileExistsError("ZIP path already exists")
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as out:
        for file in sorted(destination.rglob("*")):
            if file.is_file():
                out.write(file, file.relative_to(destination.parent))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    path.with_suffix(".zip.sha256").write_text(
        digest + "  " + path.name + "\n", encoding="ascii")
    return path


def main():
    if os.name != "nt":
        raise RuntimeError("Build Windows EXE on Windows runner only")
    output = ROOT / "dist/VoiceAssistant-CalibrationLab-Windows-x64"
    if output.exists() or output.with_suffix(".zip").exists():
        raise FileExistsError("Build outputs already exist")
    temp = ROOT / "build/calibration-lab" / uuid.uuid4().hex
    temp.mkdir(parents=True)
    cmd = [
        sys.executable, "-m", "PyInstaller",
        "--onefile", "--windowed", "--clean", "--noconfirm",
        "--name", "VoiceAssistantCalibrationLab",
        "--distpath", str(temp / "dist"),
        "--workpath", str(temp / "work"),
        "--specpath", str(temp),
        str(ROOT / "scripts/calibration_lab_gui.py"),
    ]
    subprocess.run(cmd, check=True, cwd=ROOT)
    exe = temp / "dist/VoiceAssistantCalibrationLab.exe"
    if not exe.is_file():
        raise FileNotFoundError(exe)
    stage(output, exe)
    subprocess.run([str(output / "VoiceAssistantCalibrationLab.exe"), "--check"],
                   cwd=output, timeout=40, check=True)
    # Integration smoke FROM STAGED BUNDLE, not the repository checkout.
    # Use disposable output outside the ZIP. No executable Windows actions,
    # no local real model loading or calibration.
    smoke = temp / "bundle-smoke"
    subprocess.run([
        sys.executable, "-m", "scripts.calibration_lab_batch",
        "--repeat", "1", "--out-root", str(smoke)], cwd=output,
        timeout=60, check=True)
    report_paths = list(smoke.glob("*/BATCH_SUMMARY.json"))
    if len(report_paths) != 1:
        raise RuntimeError("Packaged batch smoke report missing")
    import json
    report = json.loads(report_paths[0].read_text(encoding="utf-8"))
    if (report.get("execution_authorized") is not False
            or report.get("fixture_replay", {}).get("observations") != 18
            or report.get("errors")):
        raise RuntimeError("Packaged batch smoke unsafe or incomplete")
    # Also verify the new generated balanced suite from the staged source.
    smoke_balanced = temp / "bundle-balanced"
    subprocess.run([
        sys.executable, "-m", "scripts.calibration_lab_batch",
        "--suite", "balanced", "--repeat", "1",
        "--out-root", str(smoke_balanced)], cwd=output,
        timeout=120, check=True)
    balanced_reports = list(smoke_balanced.glob("*/BATCH_SUMMARY.json"))
    if len(balanced_reports) != 1:
        raise RuntimeError("Packaged balanced benchmark missing")
    balanced_report = json.loads(balanced_reports[0].read_text(encoding="utf-8"))
    if (balanced_report.get("execution_authorized") is not False
            or balanced_report.get("case_count") != 256
            or balanced_report.get("errors")
            or balanced_report.get("fixture_replay", {}).get("observations") != 256):
        raise RuntimeError("Packaged balanced benchmark unsafe or incomplete")
    # T36 retraining CLI is shipped as SOURCE and must import without torch
    # when only showing help. Actual CUDA fit is user-opt-in and not CI-run.
    subprocess.run([sys.executable, "-m", "scripts.t36_targeted_retrain", "--help"],
                   cwd=output, timeout=20, check=True,
                   stdout=subprocess.DEVNULL)
    print("Built package:", archive(output))


if __name__ == "__main__":
    main()
