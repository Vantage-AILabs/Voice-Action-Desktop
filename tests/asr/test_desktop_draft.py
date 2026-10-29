import json
import tempfile
import unittest
from pathlib import Path

from src.asr.desktop_draft import (
    INTENTS, PARTITIONS, copy_verified, make_record, validate,
    verify_package, write_package,
)
from src.asr import desktop_draft
from src.asr.desktop_review import revise_rows


class DesktopDraftTests(unittest.TestCase):
    def test_revision_keeps_both_search_matches_and_avoids_destination_collision(self):
        original = [make_record(part, p, intent, j)
                    for p, part in enumerate(PARTITIONS) for intent in INTENTS for j in range(5)]
        rows, changes, _ = revise_rows(original, vars(desktop_draft))
        self.assertEqual(sum(c["search_relevance_changed"] for c in changes), 6)
        for row in rows:
            if row["intent"] == "FIND_FILE" and row["scenario"] == "similar_name_distractor":
                self.assertEqual(row["offline_original_goal"]["search_relevance"], ["file-1", "file-3"])
            if row["scenario"] == "duplicate_basename":
                self.assertEqual({f["parent_id"] for f in row["workspace"]["files"]}, {"inbox", "other"})
        # The original snapshot remains untouched.
        self.assertTrue(all("draft_revision" not in row for row in original))

    def test_ambiguity_is_not_resolved_to_hidden_source(self):
        row = make_record("upstream_fit", 0, "MOVE_FILE", 2)
        proposal = row["offline_expected_proposal"]
        self.assertIsNone(proposal["arguments"]["source_id"])
        self.assertEqual(proposal["resolution_status"], "ambiguous")
        self.assertEqual(row["offline_original_goal"]["expected_effect"], "no_mutation")

    def test_missing_destination_remains_null(self):
        row = make_record("test", 5, "COPY_FILE", 3)
        self.assertIsNone(row["offline_expected_proposal"]["arguments"]["destination_id"])
        self.assertEqual(row["offline_expected_proposal"]["missing_fields"], ["destination_id"])

    def test_partition_text_collision_is_rejected(self):
        rows = [make_record(part, p, intent, j)
                for p, part in enumerate(PARTITIONS) for intent in INTENTS for j in range(5)]
        rows[40]["reference_text"] = rows[0]["reference_text"]
        with self.assertRaises(AssertionError):
            validate(rows)

    def test_corruption_and_different_existing_copy_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            package, backup = root / "source", root / "backup"
            # No optional validator dependency is needed for integrity tests.
            write_package(package, None)
            copy_verified(package, backup)
            copy_verified(package, backup)
            target = backup / "plan.json"
            original = target.read_bytes()
            target.write_bytes(b"X" + original[1:])
            with self.assertRaises(ValueError):
                verify_package(backup)
            with self.assertRaises(ValueError):
                copy_verified(package, backup)
            runtime_rows = [json.loads(line) for line in (package / "runtime_inputs.jsonl").read_text().splitlines()]
            self.assertTrue(all(set(r) == {"request_id", "reference_text", "workspace"} for r in runtime_rows))


if __name__ == "__main__":
    unittest.main()
