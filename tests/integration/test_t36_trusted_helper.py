"""Regression: a selected model folder must not supply executable inference code."""
import sys
from types import ModuleType
from pathlib import Path

import pytest

from src.nlu.model_backends import DistilBERTT36Backend


def test_external_python_is_never_executed(tmp_path, monkeypatch):
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "model.pt").write_bytes(b"stub")
    marker = tmp_path / "external-executed"
    (tmp_path / "portable_inference.py").write_text(
        "from pathlib import Path\n"
        f"Path({str(marker)!r}).touch()\n"
        "raise AssertionError('external helper must never execute')\n",
        encoding="utf-8",
    )
    trusted = ModuleType("src.nlu.t36_portable")
    trusted.load_release = lambda root, device: (root, device)
    trusted.predict_text = lambda text, model, tokenizer: {
        "text": text, "root": model, "device": tokenizer
    }
    import src.nlu as package
    monkeypatch.setitem(sys.modules, "src.nlu.t36_portable", trusted)
    monkeypatch.setattr(package, "t36_portable", trusted, raising=False)
    backend = DistilBERTT36Backend(tmp_path)
    assert backend.predict("Open Notepad") == {
        "text": "Open Notepad", "root": str(tmp_path), "device": "cpu"
    }
    assert not marker.exists()


def test_missing_weights_fail_before_loading(tmp_path):
    with pytest.raises(FileNotFoundError, match="model/model.pt"):
        DistilBERTT36Backend(tmp_path)
