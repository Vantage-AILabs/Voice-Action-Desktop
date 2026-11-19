"""Regression against training from the inference-only T36 release factory.

The original portable T36 load_release() is decorated with
@torch.inference_mode(); the retrainer must NOT use it when optimizing weights.
"""
from pathlib import Path
from types import SimpleNamespace
import inspect
import sys
import types

import pytest

from scripts import t36_targeted_retrain as trainer


def test_training_does_not_call_portable_inference_factory():
    text = inspect.getsource(trainer.train)
    assert "module.load_release(" not in text
    assert "load_trainable_release(" in text
    assert "verify_trainable_gradients(" in text
    assert "module.load_release(" not in inspect.getsource(
        trainer._evaluate_from_checkpoint)


def test_cpu_trainable_checkpoint_and_gradient_preflight(tmp_path, monkeypatch):
    """Tiny synthetic checkpoint exercises real torch autograd, when installed.

    No Internet, model download or private T36 checkpoint. The CI job
    intentionally runs without torch, so this part skips there.
    """
    torch = pytest.importorskip("torch")
    nn = torch.nn

    class Config:
        dim = 8

        @staticmethod
        def from_pretrained(path, *, local_files_only):
            assert local_files_only
            return Config()

    class Encoder(nn.Module):
        def __init__(self, config):
            super().__init__()
            self.embeddings = nn.Module()
            self.embeddings.word_embeddings = nn.Embedding(40, config.dim)
            self.embeddings.position_embeddings = nn.Embedding(16, config.dim)

        def forward(self, *, input_ids, attention_mask):
            pos = torch.arange(input_ids.size(1), device=input_ids.device)[None, :]
            z = (self.embeddings.word_embeddings(input_ids) +
                 self.embeddings.position_embeddings(pos))
            return SimpleNamespace(last_hidden_state=z)

    class JointBIO(nn.Module):
        def __init__(self, encoder):
            super().__init__()
            self.encoder = encoder
            self.intent_head = nn.Linear(8, 2)
            self.bio_head = nn.Linear(8, 2)

        def forward(self, batch):
            hidden = self.encoder(input_ids=batch["input_ids"],
                                  attention_mask=batch["attention_mask"]).last_hidden_state
            return self.intent_head(hidden[:, 0]), self.bio_head(hidden), hidden

    class Tokenizer:
        pad_token_id = 0
        is_fast = True

        @staticmethod
        def from_pretrained(path, *, use_fast, local_files_only):
            assert local_files_only and use_fast
            return Tokenizer()

    fake_transformers = types.ModuleType("transformers")
    fake_transformers.DistilBertConfig = Config
    fake_transformers.DistilBertModel = Encoder
    fake_transformers.AutoTokenizer = Tokenizer
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)

    model_path = tmp_path / "model"
    (tmp_path / "tokenizer").mkdir()
    model_path.mkdir()
    original = JointBIO(Encoder(Config()))
    torch.save(original.state_dict(), model_path / "model.pt")
    original_sha = trainer.sha256(model_path / "model.pt")
    portable = SimpleNamespace(JointBIO=JointBIO)

    loaded, tokenizer = trainer.load_trainable_release(
        tmp_path, portable, device=torch.device("cpu"), torch=torch)
    assert all(not p.is_inference() and p.requires_grad for p in loaded.parameters())
    examples = [
        {"input_ids": [1, 2, 3, 4], "bio_labels": [-100, 0, 1, -100],
         "intent_id": 0},
        {"input_ids": [1, 2, 3, 4], "bio_labels": [-100, 1, 0, -100],
         "intent_id": 1},
    ]
    loss = trainer.verify_trainable_gradients(
        loaded, tokenizer, examples, torch, torch.nn.functional,
        device=torch.device("cpu"))
    assert loss > 0.0
    assert trainer.sha256(model_path / "model.pt") == original_sha
    assert all(p.grad is None for p in loaded.parameters())
