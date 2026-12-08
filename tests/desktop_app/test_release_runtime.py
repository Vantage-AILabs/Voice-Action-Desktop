import json
from types import SimpleNamespace

import pytest

from src.desktop_app import gpu_runtime
from src.desktop_app.entrypoint import configure_bundled_models


@pytest.mark.parametrize("label", ["CUDA Version", "CUDA UMD Version"])
def test_nvidia_labels(monkeypatch, label):
    monkeypatch.setattr(gpu_runtime.shutil, "which", lambda _: "nvidia-smi")
    monkeypatch.setattr(gpu_runtime.subprocess, "run",
                        lambda args, **_: SimpleNamespace(stdout="GPU 0: Example\n" if "-L" in args
                                                          else f"Driver {label}: 12.8"))
    assert gpu_runtime.nvidia_diagnostics() == {"gpu_detected": True, "driver_cuda": "12.8"}


@pytest.mark.parametrize("detected, category", [(True, "incompatible_runtime"), (False, "unavailable_hardware")])
def test_cpu_runtime_reports_hardware_separately(monkeypatch, detected, category):
    monkeypatch.setattr(gpu_runtime, "nvidia_diagnostics", lambda: {"gpu_detected": detected})
    monkeypatch.setattr(gpu_runtime, "import_module", lambda _: SimpleNamespace(version=SimpleNamespace(cuda=None)))
    with pytest.raises(gpu_runtime.QwenRuntimeError) as error:
        gpu_runtime.require_qwen_cuda()
    assert error.value.category == category


def test_bundle_preserves_custom_paths_and_enforces_r2_identity(tmp_path, monkeypatch):
    root = tmp_path / "models"
    for component in ("whisper", "distilbert", "verifier"):
        (root / component).mkdir(parents=True)
    settings = tmp_path / "prefs.json"
    custom = str(tmp_path / "external")
    monkeypatch.setattr("src.desktop_app.models.inspect_release",
                        lambda *_: {"ready_to_load": True, "model_sha256": "wrong-verifier"})
    settings.write_text(json.dumps({"models": {"whisper": {"path": custom}}, "roots": ["approved"]}))
    configure_bundled_models(settings, root)
    result = json.loads(settings.read_text())
    assert result["roots"] == ["approved"] and result["nlu_mode"] == "distilbert_only"
    assert result["models"]["whisper"]["path"] == custom
    assert set(result["models"]) == {"whisper", "distilbert"}


def test_split_qwen_pack_keeps_cpu_models_on_fresh_config(tmp_path, monkeypatch):
    from src.desktop_app.models import R2_SHA

    cpu = tmp_path / "Product" / "models"
    gpu = tmp_path / "QwenPack" / "models"
    for component in ("whisper", "distilbert", "verifier"):
        (cpu / component).mkdir(parents=True)
    (gpu / "qwen" / "adapter").mkdir(parents=True)
    (gpu / "qwen" / "base").mkdir(parents=True)
    monkeypatch.setattr("src.desktop_app.models.inspect_release",
                        lambda *_: {"ready_to_load": True, "model_sha256": R2_SHA})
    settings = tmp_path / "prefs.json"
    configure_bundled_models(settings, cpu, qwen_models_root=gpu)
    result = json.loads(settings.read_text(encoding="utf-8"))
    assert result["nlu_mode"] == "distilbert_only"
    assert set(result["models"]) == {"whisper", "distilbert", "verifier", "qwen"}
    for component in ("whisper", "distilbert", "verifier"):
        assert result["models"][component]["path"] == str(cpu / component)
    assert result["models"]["qwen"]["path"] == str(gpu / "qwen" / "adapter")
    assert result["models"]["qwen"]["base_path"] == str(gpu / "qwen" / "base")
