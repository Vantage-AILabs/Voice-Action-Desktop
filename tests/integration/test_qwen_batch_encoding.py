"""Qwen inference accepts tensor and recent Transformers BatchEncoding outputs.

No model weights, GPU, or network required: this is an adapter regression test.
"""
import unittest
from types import SimpleNamespace
import torch
from src.nlu.model_backends import Qwen4BQLoRABackend


class DummyModel:
    def get_input_embeddings(self):
        return SimpleNamespace(weight=torch.zeros(1))

    def generate(self, **kwargs):
        self.last = kwargs
        return torch.tensor([[1, 2, 3, 4]])


class DummyTokenizer:
    pad_token_id = 0
    eos_token_id = 5

    def __init__(self, output):
        self.output = output

    def apply_chat_template(self, *args, **kwargs):
        return self.output

    def decode(self, tokens, **kwargs):
        assert tokens.tolist() == [4]
        return ' {"intent":"OPEN_APP","slots":[]} '


class QwenBatchEncodingTests(unittest.TestCase):
    def check(self, tokens):
        backend = Qwen4BQLoRABackend.__new__(Qwen4BQLoRABackend)
        backend.tokenizer = DummyTokenizer(tokens)
        backend.model = DummyModel()
        backend.max_new_tokens = 160
        output = backend.predict('Open Notepad')
        self.assertEqual(output, '{"intent":"OPEN_APP","slots":[]}')
        self.assertEqual(backend.model.last['input_ids'].tolist(), [[1, 2, 3]])
        self.assertEqual(backend.model.last['attention_mask'].tolist(), [[1, 1, 1]])

    def test_legacy_tensor(self):
        self.check(torch.tensor([[1, 2, 3]]))

    def test_batch_encoding_with_attention_mask(self):
        self.check({'input_ids': torch.tensor([[1, 2, 3]]),
                    'attention_mask': torch.ones(1, 3, dtype=torch.long)})

    def test_batch_encoding_without_attention_mask(self):
        self.check({'input_ids': torch.tensor([[1, 2, 3]])})


if __name__ == '__main__':
    unittest.main()
