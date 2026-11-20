"""Headless GUI logic tests; Tk windows are not required for CI."""
import json
from pathlib import Path
import sys

# The repository directory "packaging" must not shadow the PyPI packaging module.
import importlib.util
_bundle_spec = importlib.util.spec_from_file_location(
    "_calibration_lab_bundle", Path("packaging/calibration_lab/build_windows.py"))
_bundle = importlib.util.module_from_spec(_bundle_spec)
assert _bundle_spec.loader is not None
_bundle_spec.loader.exec_module(_bundle)
stage, archive = _bundle.stage, _bundle.archive
from scripts.calibration_lab_gui import (
    blank_config, candidate_python, check_bundle, command_for_python,
    discover_model_folders, merge_previous_config, read_json, report_folders,
    runtime_summary, validate_model,
)


def touch(base, relative):
    path = base / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"dummy-not-a-model")


def test_import_from_previous_app_does_not_copy_approvals(tmp_path):
    qwen = tmp_path / "adapter"
    t36 = tmp_path / "t36"
    verifier = tmp_path / "verifier"
    for key, folder, files in (
        ("qwen", qwen, ["adapter_config.json", "adapter_model.safetensors"]),
        ("distilbert", t36, ["portable_inference.py", "model/model.pt"]),
        ("verifier", verifier, [
            "model.safetensors", "encoder_config/config.json",
            "tokenizer/tokenizer_config.json"])):
        for file in files:
            touch(folder, file)
    overlay = tmp_path / "overlay.safetensors"
    calibration = tmp_path / "calibration.json"
    overlay.write_bytes(b"test")
    calibration.write_text("{}", encoding="utf-8")
    old = {
        "roots": ["C:/PRIVATE"], "apps": {"credentials": "not-imported"},
        "models": {
            "qwen": {"path": str(qwen), "base_path": str(tmp_path / "base"),
                     "device": "cuda"},
            "distilbert": {"path": str(t36), "device": "cpu"},
            "verifier": {"path": str(verifier), "overlay": str(overlay),
                         "calibration": str(calibration)},
        },
    }
    fresh = blank_config()
    imported = merge_previous_config(fresh, old)
    assert set(imported) == {"qwen", "distilbert", "verifier"}
    assert fresh["nlu"]["qwen"]["enabled"] is True
    assert fresh["nlu"]["distilbert"]["enabled"] is True
    assert fresh["verifier"]["overlay"] == str(overlay)
    assert "roots" not in fresh
    assert "apps" not in fresh
    assert "credentials" not in json.dumps(fresh)
    assert merge_previous_config(fresh, old) == []


def test_stale_old_app_path_is_ignored(tmp_path):
    cfg = blank_config()
    imported = merge_previous_config(cfg, {"models": {
        "qwen": {"path": str(tmp_path / "removed-folder")}}})
    assert imported == []
    assert cfg["nlu"]["qwen"]["enabled"] is False


def test_model_checks_are_read_only_and_detailed(tmp_path):
    ok, why = validate_model("distilbert", str(tmp_path / "none"))
    assert not ok and "No model folder" in why
    root = tmp_path / "release"
    touch(root, "portable_inference.py")
    ok, why = validate_model("distilbert", str(root))
    assert not ok and "model/model.pt" in why
    touch(root, "model/model.pt")
    ok, why = validate_model("distilbert", str(root))
    assert ok and "found" in why


def test_existing_runtime_auto_detection_and_report_format(tmp_path):
    python = tmp_path / ".venv-desktop/Scripts/python.exe"
    touch(tmp_path, ".venv-desktop/Scripts/python.exe")
    cfg = blank_config()
    cfg["python"] = str(python)
    paths = candidate_python(cfg, tmp_path, tmp_path / "other-app")
    assert paths[0] == str(python)
    assert command_for_python("py -3.11") == ["py", "-3.11"]
    report_root = tmp_path / "runs"
    run = report_root / "run-1"
    run.mkdir(parents=True)
    (run / "BATCH_SUMMARY.json").write_text("{}", encoding="utf-8")
    assert report_folders(report_root) == [run]
    result = runtime_summary({
        "fixture_replay": {"status": "completed", "observations": 90},
        "local_nlu": {"qwen": {"status": "error", "error_type": "ModuleNotFoundError"}}
    })
    assert "ModuleNotFoundError" in result
    assert "NOT real NLU accuracy" in result
    assert "No action was executed" in result


def test_package_stages_safe_source_without_weights(tmp_path):
    launcher = tmp_path / "dummy-executable.exe"
    launcher.write_bytes(b"exe-test")
    destination = tmp_path / "calibration-gui"
    stage(destination, launcher)
    assert check_bundle(destination)
    assert (destination / "scripts/calibration_lab_gui.py").is_file()
    assert (destination / "configs/calibration_lab/registry.json").is_file()
    assert not list(destination.rglob("*.safetensors"))
    assert not (destination / "artifacts").exists()
    manifest = read_json(destination / "bundle-manifest.json")
    assert manifest["execution_authorized"] is False
    assert manifest["contains_model_weights"] is False
    zipped = archive(destination)
    assert zipped.is_file()
    assert zipped.with_suffix(".zip.sha256").is_file()


def test_gui_headless_check_on_source():
    from scripts.calibration_lab_gui import main
    assert main(["--check"]) == 0


def test_bounded_model_detection_preserves_multiple_options(tmp_path):
    root = tmp_path / "previous-app"
    for name in ("qwen-old", "qwen-new"):
        touch(root / name, "adapter_config.json")
        touch(root / name, "adapter_model.safetensors")
    touch(root / "T36", "portable_inference.py")
    touch(root / "T36", "model/model.pt")
    detected = discover_model_folders([root])
    assert len(detected["qwen"]) == 2
    assert detected["distilbert"] == [str(root / "T36")]
    assert discover_model_folders([tmp_path / "nonexistent"]) == {
        "qwen": [], "distilbert": []}
    assert discover_model_folders([root], max_depth=0) == {
        "qwen": [], "distilbert": []}
