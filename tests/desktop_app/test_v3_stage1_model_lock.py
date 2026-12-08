"""V3 model lock proof: no audio, OS action or private path disclosure."""
import json
from pathlib import Path
from scripts.v3_stage1_model_lock import lock_models, main


def test_stage1_lock_hashes_small_local_files_and_redacts_paths(tmp_path):
    qwen = tmp_path / "private-name" / "qwen"
    qwen.mkdir(parents=True)
    (qwen / "adapter_config.json").write_text("{}", encoding="utf-8")
    (qwen / "adapter_model.safetensors").write_bytes(b"fake-test-bytes")
    base = tmp_path / "private-name" / "base"
    base.mkdir()
    (base / "config.json").write_text("{}", encoding="utf-8")
    (base / "model-00001-of-00001.safetensors").write_bytes(b"tiny-test-shard")
    conf = {"models": {"qwen": {"path": str(qwen), "base_path": str(base), "device": "cuda"}}}
    manifest = lock_models(conf)
    entry = manifest["models"]["qwen"]
    assert entry["configured"] is True
    assert entry["required_files_present"] is True
    assert entry["base_weights_fully_hashed"] is False
    assert "adapter_model.safetensors" in entry["files"]
    assert entry["files"]["adapter_model.safetensors"]["bytes"] == len(b"fake-test-bytes")
    assert len(entry["files"]["adapter_model.safetensors"]["sha256"]) == 64
    assert "private-name" not in json.dumps(manifest)
    assert manifest["models"]["verifier"]["configured"] is False
    assert manifest["models"]["verifier"]["missing"]


def test_stage1_lock_full_qwen_base_and_missing_model(tmp_path):
    qwen = tmp_path / "adapter"
    qwen.mkdir()
    base = tmp_path / "base"
    base.mkdir()
    (base / "model-00001-of-00001.safetensors").write_bytes(b"test")
    manifest = lock_models({"models": {"qwen": {"path": str(qwen), "base_path": str(base)}}},
                           full_qwen_base=True)
    entry = manifest["models"]["qwen"]
    assert entry["required_files_present"] is False
    assert "adapter_model.safetensors" in entry["missing"]
    assert entry["base_weights_fully_hashed"] is True
    assert "base/model-00001-of-00001.safetensors" in entry["files"]


def test_stage1_lock_cli_writes_private_ignored_manifest(tmp_path):
    conf = tmp_path / "desktop-config.json"
    out = tmp_path / "model_lock.json"
    conf.write_text(json.dumps({"models": {}}), encoding="utf-8")
    assert main(["--config", str(conf), "--out", str(out)]) == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["nlu_default"] == "qwen_only"
    assert data["models"]["whisper"]["required_files_present"] is False
