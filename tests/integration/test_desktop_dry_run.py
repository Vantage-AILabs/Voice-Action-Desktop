"""Offline tests of contract adaptation and fail-closed observability."""
import unittest

from src.integration.dry_run import DesktopDryRun
from src.nlu.unified_runtime import UnifiedNLURuntime
from src.policy.rules import proposal_fingerprint
from src.resolver.er_runtime import Registry, Resolver
from src.shared.contracts import ASRResult, VerifierResult


class StubParser:
    def __init__(self, intent, slots):
        self.payload = {"intent": intent, "slots": slots}

    def predict(self, text):
        return self.payload


class StubVerifier:
    def __init__(self, invalid_binding=False):
        self.calls = 0
        self.invalid_binding = invalid_binding
        self.last = None

    def score(self, asr, parse, proposal, evidence, *, resolver_config_id):
        self.calls += 1
        self.last = (asr, parse, proposal, evidence, resolver_config_id)
        return VerifierResult(
            request_id="wrong" if self.invalid_binding else proposal.request_id,
            proposal_fingerprint=proposal_fingerprint(proposal),
            feature_schema_version="test-only",
            producer_config_ids={"asr": asr.asr_producer,
                                 "nlu": parse.parser_producer,
                                 "resolver": resolver_config_id},
            semantic_logit=1.25,
            status="uncalibrated",
        )


class DesktopDryRunTests(unittest.TestCase):
    def setUp(self):
        self.registry = Registry([
            {"entity_id": "app_chrome", "entity_type": "app", "name": "Chrome"},
            {"entity_id": "file_draft", "entity_type": "file",
             "name": "draft.docx", "aliases": ["project draft"]},
            {"entity_id": "file_report_1", "entity_type": "file",
             "name": "report.pdf", "aliases": ["report"]},
            {"entity_id": "file_report_2", "entity_type": "file",
             "name": "report.pdf", "aliases": ["report"]},
            {"entity_id": "folder_archive", "entity_type": "folder", "name": "Archive"},
        ], "integration-fixture-001")

    def pipeline(self, intent, slots, verifier=None):
        backend = StubParser(intent, slots)
        nlu = UnifiedNLURuntime(Resolver(self.registry), distilbert=backend)
        return DesktopDryRun(nlu, verifier=verifier)

    def test_unique_open_app_scores_without_authorizing_execution(self):
        verifier = StubVerifier()
        result = self.pipeline("OPEN_APP", [{"role": "APP", "value": "Chrome"}],
                               verifier).run_text("Open Chrome", request_id="a")
        self.assertEqual(result["verifier_state"], "uncalibrated")
        self.assertEqual(verifier.calls, 1)
        self.assertEqual(result["decision"]["reason_code"], "hard_checks_required")
        self.assertFalse(result["execution_authorized"])
        self.assertEqual(verifier.last[1].slot_spans[0].start, 5)
        self.assertEqual(verifier.last[1].parser_producer, "distilbert_t36")

    def test_spoken_pdf_rename_keeps_evidence_and_exact_spans(self):
        verifier = StubVerifier()
        result = self.pipeline("RENAME_FILE", [
            {"role": "SOURCE", "value": "project draft"},
            {"role": "NEW_NAME", "value": "annual report dot pdf"},
        ], verifier).run_text("Rename project draft to annual report dot pdf",
                             request_id="rename")
        self.assertEqual(result["action_proposal"]["arguments"]["new_name"],
                         "annual report.pdf")
        self.assertEqual(result["verifier_state"], "uncalibrated")
        self.assertEqual(verifier.last[3]["entity_lookups"][0]["method"], "exact")
        self.assertFalse(result["execution_authorized"])

    def test_ambiguous_source_is_clarification_not_scored(self):
        verifier = StubVerifier()
        result = self.pipeline("COPY_FILE", [
            {"role": "SOURCE", "value": "report"},
            {"role": "DESTINATION", "value": "Archive"},
        ], verifier).run_text("Copy report to Archive", request_id="b")
        self.assertEqual(result["action_proposal"]["resolution_status"], "ambiguous")
        self.assertEqual(result["decision"]["route"], "clarify")
        self.assertEqual(result["decision"]["clarification_field"], "source_id")
        self.assertEqual(verifier.calls, 0)
        self.assertFalse(result["execution_authorized"])

    def test_create_folder_without_location_requires_clarification(self):
        result = self.pipeline("CREATE_FOLDER", [
            {"role": "NEW_NAME", "value": "Reports"},
        ]).run_text("Create folder Reports", request_id="c")
        self.assertIsNone(result["action_proposal"]["arguments"]["destination_id"])
        self.assertEqual(result["decision"]["route"], "clarify")
        self.assertEqual(result["decision"]["clarification_field"], "destination_id")
        self.assertFalse(result["execution_authorized"])

    def test_repeated_mention_does_not_fabricate_span(self):
        verifier = StubVerifier()
        result = self.pipeline("FIND_FILE", [
            {"role": "QUERY", "value": "report"},
        ], verifier).run_text("Find report report", request_id="d")
        self.assertEqual(result["parse_result"]["status"], "slot_alignment_ambiguous")
        self.assertEqual(result["verifier_state"], "not_eligible")
        self.assertEqual(verifier.calls, 0)

    def test_no_action_stays_non_executable(self):
        result = self.pipeline("NO_ACTION", []).run_text(
            "Do not open Chrome", request_id="e")
        self.assertEqual(result["decision"]["route"], "no_action")
        self.assertIsNone(result["verifier_result"])
        self.assertFalse(result["execution_authorized"])

    def test_bad_verifier_identity_is_discarded(self):
        result = self.pipeline("OPEN_APP", [
            {"role": "APP", "value": "Chrome"},
        ], StubVerifier(invalid_binding=True)).run_text("Open Chrome", request_id="f")
        self.assertIsNone(result["verifier_result"])
        self.assertEqual(result["verifier_state"], "invalid_verifier_binding")

    def test_no_asr_speech_blocks_nlu(self):
        result = self.pipeline("OPEN_APP", [
            {"role": "APP", "value": "Chrome"},
        ]).run_asr(ASRResult("0.1", "g", "", "no_usable_speech", "control750", 1.0))
        self.assertEqual(result["pipeline_status"], "asr_not_usable")
        self.assertIsNone(result["action_proposal"])

    def test_stale_workspace_cannot_be_scored_or_accepted(self):
        verifier = StubVerifier()
        nlu = self.pipeline("OPEN_APP", [{"role": "APP", "value": "Chrome"}], verifier)
        asr = ASRResult("0.1", "h", "Open Chrome", "ok", "fixture", 0.0)
        result = nlu.run_asr(asr, current_workspace_version="old-snapshot")
        self.assertEqual(result["decision"]["reason_code"], "stale_state")
        self.assertEqual(verifier.calls, 0)

    def test_missing_nlu_backend_is_fail_closed(self):
        nlu = UnifiedNLURuntime(Resolver(self.registry))
        result = DesktopDryRun(nlu).run_text("Open Chrome", request_id="i")
        self.assertEqual(result["pipeline_status"], "nlu_unavailable")
        self.assertFalse(result["execution_authorized"])


if __name__ == "__main__":
    unittest.main()
