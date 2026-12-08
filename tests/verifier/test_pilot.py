import unittest

import torch
from torch.nn import functional as F
from transformers import DistilBertConfig, DistilBertModel

from src.policy.rules import decide, proposal_fingerprint
from src.shared.contracts import ActionArguments, ActionProposal, Ambiguity
from src.verifier.features import FEATURE_NAMES, pack_features
from src.verifier.model import Verifier, masked_verifier_loss


class VerifierPilotTests(unittest.TestCase):
    def test_missing_is_distinct_from_zero(self):
        packed = pack_features({"asr_no_speech_prob": 0, "source_exists": False})
        self.assertEqual(len(packed), 24)
        for field, expected_mask in (
            ("asr_no_speech_prob", 0), ("source_exists", 0), ("entity_margin", 1)
        ):
            index = FEATURE_NAMES.index(field)
            self.assertEqual(packed[index], 0)
            self.assertEqual(packed[12 + index], expected_mask)

    def test_distilbert_forward_and_unknown_task_labels(self):
        model = Verifier(DistilBertModel(DistilBertConfig(
            vocab_size=32, dim=16, hidden_dim=32, n_layers=1, n_heads=2
        )))
        ids = torch.tensor([[1, 2, 0], [3, 4, 5]])
        features = torch.tensor([pack_features({}), pack_features({"is_mutation": True})])
        semantic, task = model(ids, ids.ne(0), features)
        self.assertEqual((semantic.shape, task.shape), ((2,), (2,)))
        # A matching proposal can disagree with the original spoken goal.
        semantic_targets = torch.tensor([1., 1.])
        task_targets = torch.tensor([0., float("nan")])
        loss = masked_verifier_loss(semantic, task, semantic_targets, task_targets)
        expected = F.binary_cross_entropy_with_logits(semantic, semantic_targets)
        expected += F.binary_cross_entropy_with_logits(task[:1], task_targets[:1])
        torch.testing.assert_close(loss, expected)
        loss.backward()
        self.assertIsNotNone(model.task_head[0].weight.grad)

        model.zero_grad(set_to_none=True)
        semantic, task = model(ids, ids.ne(0), features)
        loss = masked_verifier_loss(
            semantic, task, semantic_targets, torch.full_like(task, float("nan"))
        )
        loss.backward()
        self.assertIsNone(model.task_head[0].weight.grad)
        self.assertIsNone(model.numeric_projection.weight.grad)

    def test_policy_preview_cancel_and_stale_binding(self):
        proposal = ActionProposal(
            "0.1", "test-move", "v1", "MOVE_FILE",
            ActionArguments(source_id="f1", destination_id="d1"),
        )
        checked = proposal_fingerprint(proposal)
        decision = decide(proposal, current_workspace_version="v1", checked_fingerprint=checked)
        self.assertEqual(decision.route, "accept")
        self.assertTrue(decision.requires_confirmation)
        self.assertEqual(decision.proposal_fingerprint, checked)
        self.assertEqual(decide(
            proposal, current_workspace_version="v1", checked_fingerprint=checked,
            cancelled=True
        ).route, "no_action")
        self.assertEqual(decide(
            proposal, current_workspace_version="v2", checked_fingerprint=checked
        ).reason_code, "stale_state")
        proposal.arguments.destination_id = "d2"
        self.assertEqual(decide(
            proposal, current_workspace_version="v1", checked_fingerprint=checked
        ).reason_code, "hard_checks_required")

    def test_policy_ambiguity_and_malformed_proposal(self):
        proposal = ActionProposal(
            "0.1", "test-open", "v1", "OPEN_APP", ActionArguments(),
            resolution_status="ambiguous", ambiguities=[Ambiguity("app_id", ["a", "b"])],
        )
        decision = decide(proposal, current_workspace_version="v1")
        self.assertEqual((decision.route, decision.candidate_options), ("clarify", ["a", "b"]))
        self.assertEqual(decide(
            proposal, current_workspace_version="v1", clarification_turns=2
        ).route, "reject")
        proposal.ambiguities.clear()
        self.assertEqual(decide(proposal, current_workspace_version="v1").route, "reject")


if __name__ == "__main__":
    unittest.main()
