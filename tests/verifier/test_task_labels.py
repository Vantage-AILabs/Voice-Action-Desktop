import unittest
from dataclasses import asdict, replace

from src.shared.contracts import ActionArguments, ActionProposal
from src.verifier.challenge import challenge_pairs
from src.verifier.task_labels import label_task


class TaskLabelTests(unittest.TestCase):
    def test_exact_identity_and_arguments(self):
        proposal = ActionProposal("0.1", "r1", "v1", "MOVE_FILE",
                                  ActionArguments(source_id="a", destination_id="b"))
        goal = {"intent": "MOVE_FILE", "resolution_status": "complete",
                "arguments": {"source_id": "a", "destination_id": "b"}}

        def score(value, expected=goal):
            return label_task(asdict(value), expected, request_id="r1",
                              workspace_version="v1")[0]

        self.assertEqual(score(proposal), 1)
        self.assertEqual(score(replace(proposal, intent="COPY_FILE")), 0)
        self.assertEqual(score(replace(proposal, arguments=ActionArguments(
            source_id="a", destination_id="other"))), 0)
        self.assertIsNone(score(replace(proposal, workspace_version="v2")))
        self.assertIsNone(score(proposal, {**goal, "resolution_status": "ambiguous"}))
        self.assertEqual(score(proposal, {
            "intent": "NO_ACTION", "resolution_status": "no_action",
        }), 0)

    def test_challenges_keep_transcript_and_mask_task(self):
        row = {"split": "model_select", "kind": "positive", "proposed_intent": "COPY_FILE",
               "transcript": "Copy a into b", "proposed_slots": [
                   {"slot_type": "SOURCE", "value": "a"},
                   {"slot_type": "DESTINATION", "value": "b"},
               ]}
        pairs = list(challenge_pairs(row))
        self.assertEqual([kind for kind, _, _ in pairs], ["copy_vs_move", "swapped_roles"])
        for _, positive, negative in pairs:
            self.assertEqual(positive["transcript"], negative["transcript"])
            self.assertEqual((positive["y_sem"], negative["y_sem"]), (1, 0))
            self.assertIsNone(negative["y_task"])
        self.assertEqual(pairs[0][2]["proposed_intent"], "MOVE_FILE")
        self.assertEqual(pairs[1][2]["proposed_slots"][0]["value"], "b")
        self.assertEqual(list(challenge_pairs({**row, "split": "fit"})), [])
