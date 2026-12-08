import unittest

import torch
from transformers import DistilBertConfig, DistilBertModel

from src.verifier.model import Verifier
from src.verifier.task_training import fit_task_epoch


class TaskTrainingTests(unittest.TestCase):
    def test_task_updates_leave_semantic_scores_identical(self):
        torch.manual_seed(17)
        model = Verifier(DistilBertModel(DistilBertConfig(
            vocab_size=32, dim=16, hidden_dim=32, n_layers=1, n_heads=2,
        ))).eval()
        ids = torch.tensor([[1, 2], [2, 3], [4, 5]])
        mask = torch.ones_like(ids)
        features = torch.zeros(3, 24)
        with torch.no_grad():
            before, _ = model(ids, mask, features)
        weight = model.task_head[-1].weight.detach().clone()
        summary = fit_task_epoch(model, [
            (ids, mask, features, torch.tensor([0., 1., float("nan")])),
        ])
        self.assertEqual(summary["known_labels"], 2)
        self.assertEqual(summary["steps"], 1)
        self.assertFalse(torch.equal(weight, model.task_head[-1].weight))
        with torch.no_grad():
            after, _ = model(ids, mask, features)
        torch.testing.assert_close(before, after, atol=0, rtol=0)
