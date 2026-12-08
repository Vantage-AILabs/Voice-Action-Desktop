"""Offline decision/dialogue regression tests. Never launch OS programs."""
import json
import unittest
from hashlib import sha256

from src.integration.decision_engine import assess_dialogue, CalibratedBand
from src.integration.dialogue_manager import DialogueManager


def fingerprint(p):
    return sha256(json.dumps(p, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


class DialogueTests(unittest.TestCase):
    def setUp(self):
        self.registry = {"workspace_version": "winapps-test-001", "entities": [
            {"entity_id": "app_chrome", "entity_type": "app", "name": "Google Chrome", "active": True},
            {"entity_id": "app_chat", "entity_type": "app", "name": "ChatGPT", "active": True},
            {"entity_id": "file_documents", "entity_type": "file", "name": "report.pdf",
             "canonical_location": "Documents/report.pdf", "active": True},
            {"entity_id": "file_downloads", "entity_type": "file", "name": "report.pdf",
             "canonical_location": "Downloads/report.pdf", "active": True},
            {"entity_id": "folder_reports", "entity_type": "folder", "name": "Reports", "active": True},
        ]}
        self.proposal = {
            "schema_version": "0.1", "request_id": "test-req-1",
            "workspace_version": "winapps-test-001", "intent": "OPEN_APP",
            "resolution_status": "complete", "missing_fields": [], "ambiguities": [],
            "arguments": {"app_id": "app_chrome", "source_id": None,
                          "destination_id": None, "new_name": None, "query": None},
        }

    def observed(self, proposal=None, *, calibrated=False, preflight="passed"):
        p = self.proposal if proposal is None else proposal
        f = fingerprint(p)
        status = "calibrated" if calibrated else "uncalibrated"
        return {"request_id": p["request_id"], "action_proposal": p,
                "asr_result": {"status": "ok", "recognized_text": "Open Chrome"},
                "decision": {"route": "reject", "reason_code": "hard_checks_required",
                             "proposal_fingerprint": f},
                "windows_app_preflight": {"status": preflight, "execution_authorized": False},
                "verifier_state": status,
                "verifier_result": {"request_id": p["request_id"], "proposal_fingerprint": f,
                                    "calibration_id": "fixture-calibration",
                                    "status": status}}

    def signal(self, output, band, *, validated=True):
        return CalibratedBand(output["request_id"],
                              output["decision"]["proposal_fingerprint"],
                              "fixture-calibration", band, validated=validated)

    def ambiguous_decision(self):
        p = json.loads(json.dumps(self.proposal))
        p["intent"] = "COPY_FILE"
        p["resolution_status"] = "ambiguous"
        p["ambiguities"] = [{"field": "source_id",
                             "candidate_ids": ["file_documents", "file_downloads"]}]
        p["arguments"] = {"app_id": None, "source_id": None,
                          "destination_id": "folder_reports",
                          "new_name": None, "query": None}
        return assess_dialogue(self.observed(p), registry=self.registry)

    def test_uncalibrated_never_spams_confirmation(self):
        route = assess_dialogue(self.observed(), registry=self.registry)
        self.assertEqual(route.route, "blocked")
        self.assertEqual(route.reason_code, "calibration_unavailable_not_blanket_confirmation")
        self.assertFalse(route.execution_authorized)

    def test_high_confidence_ready_without_asking(self):
        result = self.observed(calibrated=True)
        route = assess_dialogue(result, registry=self.registry,
                                calibrated_band=self.signal(result, "high"))
        self.assertEqual(route.route, "ready")
        self.assertIsNone(route.question)
        self.assertFalse(route.execution_authorized)

    def test_medium_confidence_confirms_named_app(self):
        result = self.observed(calibrated=True)
        route = assess_dialogue(result, registry=self.registry,
                                calibrated_band=self.signal(result, "uncertain"))
        self.assertEqual(route.route, "confirm")
        self.assertIn("Google Chrome", route.question)
        self.assertEqual(route.candidates[0].entity_id, "app_chrome")

    def test_low_confidence_repeat(self):
        result = self.observed(calibrated=True)
        route = assess_dialogue(result, registry=self.registry,
                                calibrated_band=self.signal(result, "low"))
        self.assertEqual(route.route, "repeat")

    def test_unvalidated_signal_cannot_promote(self):
        result = self.observed(calibrated=True)
        route = assess_dialogue(result, registry=self.registry,
                                calibrated_band=self.signal(result, "high", validated=False))
        self.assertEqual(route.route, "blocked")

    def test_wrong_fingerprint_cannot_promote(self):
        result = self.observed(calibrated=True)
        signal = CalibratedBand(result["request_id"], "wrong", "fixture-calibration",
                                "high", validated=True)
        self.assertEqual(assess_dialogue(result, registry=self.registry,
                                         calibrated_band=signal).route, "blocked")

    def test_preflight_required_before_fast_path(self):
        result = self.observed(calibrated=True, preflight="blocked")
        self.assertEqual(assess_dialogue(result, registry=self.registry,
                                         calibrated_band=self.signal(result, "high")).route,
                         "blocked")

    def test_ambiguous_files_offer_distinct_paths(self):
        route = self.ambiguous_decision()
        self.assertEqual(route.route, "choose")
        self.assertEqual(route.clarification_field, "source_id")
        self.assertEqual([x.entity_id for x in route.candidates],
                         ["file_documents", "file_downloads"])
        self.assertNotEqual(route.candidates[0].detail, route.candidates[1].detail)

    def test_missing_app_asks_which_not_yes_no(self):
        p = json.loads(json.dumps(self.proposal))
        p["resolution_status"] = "missing_fields"
        p["missing_fields"] = ["app_id"]
        p["arguments"]["app_id"] = None
        route = assess_dialogue(self.observed(p), registry=self.registry)
        self.assertEqual(route.route, "clarify")
        self.assertIn("Which application", route.question)

    def test_file_mutations_never_take_direct_fast_path(self):
        p = json.loads(json.dumps(self.proposal))
        p["intent"] = "MOVE_FILE"
        p["arguments"] = {"app_id": None, "source_id": "file_documents",
                          "destination_id": "folder_reports",
                          "new_name": None, "query": None}
        self.assertEqual(assess_dialogue(self.observed(p), registry=self.registry).route,
                         "review_required")

    def test_no_action_stays_no_action(self):
        p = json.loads(json.dumps(self.proposal))
        p["intent"] = "NO_ACTION"
        p["resolution_status"] = "no_action"
        self.assertEqual(assess_dialogue(self.observed(p), registry=self.registry).route,
                         "no_action")

    def test_stale_registry_blocks(self):
        registry = {**self.registry, "workspace_version": "stale"}
        route = assess_dialogue(self.observed(), registry=registry)
        self.assertEqual(route.reason_code, "stale_or_missing_registry")

    def test_unbound_policy_hash_blocks(self):
        output = self.observed()
        output["decision"]["proposal_fingerprint"] = "wrong"
        self.assertEqual(assess_dialogue(output, registry=self.registry).route, "reject")

    def test_upstream_hard_reject_cannot_be_overridden(self):
        output = self.observed(calibrated=True)
        output["decision"]["reason_code"] = "invalid_schema"
        route = assess_dialogue(output, registry=self.registry,
                                calibrated_band=self.signal(output, "high"))
        self.assertEqual(route.reason_code, "upstream_policy_rejected")

    def test_yes_returns_revalidate_never_execute(self):
        output = self.observed(calibrated=True)
        d = assess_dialogue(output, registry=self.registry,
                            calibrated_band=self.signal(output, "uncertain"))
        mgr = DialogueManager()
        self.assertEqual(mgr.begin(d).status, "awaiting_reply")
        r = mgr.reply("Yes.", request_id=d.request_id,
                      proposal_fingerprint=d.proposal_fingerprint,
                      current_workspace_version=d.workspace_version)
        self.assertEqual(r.status, "revalidate")
        self.assertEqual(r.selected_entity_id, "app_chrome")
        self.assertFalse(r.execution_authorized)
        self.assertEqual(mgr.reply("Yes", request_id=d.request_id,
                                   proposal_fingerprint=d.proposal_fingerprint,
                                   current_workspace_version=d.workspace_version).status,
                         "no_action")

    def test_no_cancels_pending_question(self):
        output = self.observed(calibrated=True)
        d = assess_dialogue(output, registry=self.registry,
                            calibrated_band=self.signal(output, "uncertain"))
        mgr = DialogueManager()
        mgr.begin(d)
        self.assertEqual(mgr.reply("No", request_id=d.request_id,
                                   proposal_fingerprint=d.proposal_fingerprint,
                                   current_workspace_version=d.workspace_version).status,
                         "cancelled")

    def test_voice_second_option_bound_to_file_id(self):
        d = self.ambiguous_decision()
        mgr = DialogueManager()
        mgr.begin(d)
        r = mgr.reply("option two", request_id=d.request_id,
                      proposal_fingerprint=d.proposal_fingerprint,
                      current_workspace_version=d.workspace_version)
        self.assertEqual(r.status, "revalidate")
        self.assertEqual(r.selected_entity_id, "file_downloads")
        self.assertFalse(r.execution_authorized)

    def test_missing_field_reply_must_be_reparsed(self):
        p = json.loads(json.dumps(self.proposal))
        p["resolution_status"] = "missing_fields"
        p["missing_fields"] = ["app_id"]
        p["arguments"]["app_id"] = None
        d = assess_dialogue(self.observed(p), registry=self.registry)
        mgr = DialogueManager()
        mgr.begin(d)
        r = mgr.reply("Google Chrome", request_id=d.request_id,
                      proposal_fingerprint=d.proposal_fingerprint,
                      current_workspace_version=d.workspace_version)
        self.assertEqual(r.status, "reparse")
        self.assertEqual(r.clarified_text, "Google Chrome")

    def test_mismatched_session_cancels_pending(self):
        d = self.ambiguous_decision()
        mgr = DialogueManager()
        mgr.begin(d)
        r = mgr.reply("two", request_id=d.request_id,
                      proposal_fingerprint=d.proposal_fingerprint,
                      current_workspace_version="changed")
        self.assertEqual(r.status, "blocked")
        self.assertEqual(mgr.reply("two", request_id=d.request_id,
                                   proposal_fingerprint=d.proposal_fingerprint,
                                   current_workspace_version=d.workspace_version).status,
                         "no_action")

    def test_timeout_cancels_pending(self):
        clock = [0.]
        mgr = DialogueManager(ttl_seconds=5, clock=lambda: clock[0])
        d = self.ambiguous_decision()
        mgr.begin(d)
        clock[0] = 6.
        self.assertEqual(mgr.reply("two", request_id=d.request_id,
                                   proposal_fingerprint=d.proposal_fingerprint,
                                   current_workspace_version=d.workspace_version).status,
                         "expired")

    def test_attempt_limit_and_busy_session(self):
        mgr = DialogueManager(max_attempts=2)
        d = self.ambiguous_decision()
        mgr.begin(d)
        self.assertEqual(mgr.begin(d).status, "blocked")
        for expected in ("awaiting_reply", "cancelled"):
            r = mgr.reply("unrecognized", request_id=d.request_id,
                          proposal_fingerprint=d.proposal_fingerprint,
                          current_workspace_version=d.workspace_version)
            self.assertEqual(r.status, expected)


if __name__ == "__main__":
    unittest.main()
