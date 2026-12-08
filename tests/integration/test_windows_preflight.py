"""Read-only Windows preflight contract tests; no OS calls or app launches."""
import unittest

from src.integration.windows_apps import build_registry, parse_start_apps_json
from src.integration.windows_preflight import check_open_app_preflight


APPS = [
    {"Name": "ChatGPT", "AppID": "OpenAI.Codex_2p2nqsd0c76g0!App"},
    {"Name": "Google Chrome", "AppID": "Chrome"},
]


class WindowsAppPreflightTests(unittest.TestCase):
    def setUp(self):
        self.installed = parse_start_apps_json(__import__("json").dumps(APPS))
        self.registry = build_registry(self.installed, approve_names=["ChatGPT"])
        self.app = self.registry["entities"][0]
        self.proposal = {
            "schema_version": "0.1",
            "request_id": "test-windows-preflight",
            "workspace_version": self.registry["workspace_version"],
            "intent": "OPEN_APP",
            "resolution_status": "complete",
            "arguments": {
                "app_id": self.app["entity_id"],
                "source_id": None, "destination_id": None,
                "new_name": None, "query": None,
            },
        }

    def run_check(self, *, proposal=None, registry=None, installed=None):
        return check_open_app_preflight(
            self.proposal if proposal is None else proposal,
            self.registry if registry is None else registry,
            self.installed if installed is None else installed,
        )

    def test_current_approved_app_passes_but_is_never_authorized(self):
        result = self.run_check()
        self.assertEqual(result["status"], "passed")
        self.assertEqual(result["reason_code"], "approved_id_still_installed")
        self.assertEqual(result["app_name"], "ChatGPT")
        self.assertEqual(result["windows_app_id"], APPS[0]["AppID"])
        self.assertFalse(result["execution_authorized"])

    def test_unapproved_chrome_cannot_pass(self):
        copy = dict(self.proposal)
        copy["arguments"] = {**self.proposal["arguments"],
                             "app_id": "app_unknown"}
        self.assertEqual(self.run_check(proposal=copy)["reason_code"],
                         "app_not_approved_or_duplicate")

    def test_stale_registry_version_fails_closed(self):
        copy = {**self.proposal, "workspace_version": "old"}
        self.assertEqual(self.run_check(proposal=copy)["reason_code"],
                         "stale_workspace_version")

    def test_invalid_nonlocal_registry_fails(self):
        self.assertEqual(
            self.run_check(registry={"workspace_version": self.registry["workspace_version"],
                                     "entities": self.registry["entities"]})["reason_code"],
            "not_local_approved_registry",
        )

    def test_missing_app_fails(self):
        self.assertEqual(self.run_check(installed=[self.installed[1]])["reason_code"],
                         "app_missing_or_duplicate_in_windows")

    def test_same_id_changed_name_fails(self):
        changed = [{**self.installed[0], "Name": "New Name"}, self.installed[1]]
        self.assertEqual(self.run_check(installed=changed)["reason_code"],
                         "installed_app_name_changed")

    def test_duplicate_current_id_fails(self):
        duplicate = self.installed + [dict(self.installed[0])]
        self.assertEqual(self.run_check(installed=duplicate)["reason_code"],
                         "app_missing_or_duplicate_in_windows")

    def test_unresolved_proposal_is_blocked(self):
        copy = {**self.proposal, "resolution_status": "missing_fields"}
        self.assertEqual(self.run_check(proposal=copy)["reason_code"],
                         "incomplete_proposal")

    def test_unexpected_arguments_fail(self):
        copy = dict(self.proposal)
        copy["arguments"] = {**self.proposal["arguments"],
                             "query": "launch something else"}
        self.assertEqual(self.run_check(proposal=copy)["reason_code"],
                         "unexpected_arguments")

    def test_other_intent_is_blocked(self):
        copy = {**self.proposal, "intent": "MOVE_FILE"}
        self.assertEqual(self.run_check(proposal=copy)["reason_code"],
                         "unsupported_intent")

    def test_modified_entity_id_fails(self):
        registry = {**self.registry, "entities": [{**self.app, "windows_app_id": "BAD"}]}
        self.assertEqual(self.run_check(registry=registry)["reason_code"],
                         "invalid_approved_app_identity")


if __name__ == "__main__":
    unittest.main()
