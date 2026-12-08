"""Manual Windows launcher: all tests offline, never start an app."""
import json
import unittest
from unittest.mock import Mock

from src.executor.windows_open_app import (
    prepare_manual_open_app, launch_confirmed_manual_app,
)
from src.integration.windows_apps import build_registry, parse_start_apps_json


APPS = [
    {"Name": "ChatGPT", "AppID": "OpenAI.Codex_2p2nqsd0c76g0!App"},
    {"Name": "Google Chrome", "AppID": "Chrome"},
    {"Name": "Control Panel", "AppID": "Microsoft.Windows.ControlPanel"},
    {"Name": "Steam Game", "AppID": "steam://rungameid/123"},
]


class ManualOpenAppTests(unittest.TestCase):
    def setUp(self):
        self.inventory = parse_start_apps_json(json.dumps(APPS))
        self.registry = build_registry(
            self.inventory, approve_names=["ChatGPT", "Google Chrome"],
            custom_aliases={"Google Chrome": ["Chrome"]},
        )

    def test_approved_app_has_read_only_preview(self):
        plan = prepare_manual_open_app("ChatGPT", self.registry, self.inventory)
        self.assertEqual(plan["status"], "ready_for_manual_confirmation")
        self.assertFalse(plan["execution_authorized"])
        self.assertEqual(plan["windows_app_id"], APPS[0]["AppID"])
        self.assertEqual(plan["confirmation_phrase"], "OPEN ChatGPT")
        self.assertEqual(plan["source"], "manual-user-choice-not-model")

    def test_unapproved_app_fails(self):
        plan = prepare_manual_open_app("Control Panel", self.registry, self.inventory)
        self.assertEqual(plan["reason_code"], "app_not_uniquely_approved")

    def test_uninstalled_approved_app_fails(self):
        without_chat = [app for app in self.inventory if app["Name"] != "ChatGPT"]
        plan = prepare_manual_open_app("ChatGPT", self.registry, without_chat)
        self.assertEqual(plan["reason_code"], "registry_changed_or_stale")

    def test_manually_edited_registry_is_rejected(self):
        bad_registry = json.loads(json.dumps(self.registry))
        bad_registry["entities"][0]["aliases"].append("arbitrary")
        plan = prepare_manual_open_app("ChatGPT", bad_registry, self.inventory)
        self.assertEqual(plan["reason_code"], "registry_changed_or_stale")

    def test_protected_system_app_is_not_launchable(self):
        registry = build_registry(self.inventory, approve_names=["Control Panel"])
        plan = prepare_manual_open_app("Control Panel", registry, self.inventory)
        self.assertEqual(plan["reason_code"], "protected_system_app")

    def test_url_or_steam_app_id_is_not_executable(self):
        registry = build_registry(self.inventory, approve_names=["Steam Game"])
        plan = prepare_manual_open_app("Steam Game", registry, self.inventory)
        self.assertEqual(plan["reason_code"], "unsupported_app_id_form")

    def test_no_execute_without_exact_confirmation(self):
        plan = prepare_manual_open_app("ChatGPT", self.registry, self.inventory)
        mock = Mock()
        result = launch_confirmed_manual_app(plan, "yes", launcher=mock)
        self.assertEqual(result["status"], "cancelled")
        mock.assert_not_called()

    def test_valid_manual_confirmation_submits_explorer_request(self):
        plan = prepare_manual_open_app("ChatGPT", self.registry, self.inventory)
        mock = Mock()
        outcome = launch_confirmed_manual_app(
            plan, "OPEN ChatGPT", launcher=mock, windows_dir=r"C:\Windows",
        )
        self.assertEqual(outcome["status"], "launch_requested")
        self.assertEqual(outcome["reason_code"],
                         "os_request_submitted_postcondition_unverified")
        mock.assert_called_once()
        args, kwargs = mock.call_args
        self.assertEqual(args[0][1], r"shell:AppsFolder" + "\\" + APPS[0]["AppID"])
        self.assertIs(kwargs["shell"], False)

    def test_invalid_plan_never_launches(self):
        mock = Mock()
        result = launch_confirmed_manual_app(
            {"status": "blocked"}, "OPEN ChatGPT", launcher=mock,
        )
        self.assertEqual(result["reason_code"], "invalid_plan")
        mock.assert_not_called()

    def test_os_launcher_errors_return_failed(self):
        plan = prepare_manual_open_app("ChatGPT", self.registry, self.inventory)
        mock = Mock(side_effect=OSError("simulated explorer error"))
        result = launch_confirmed_manual_app(
            plan, "OPEN ChatGPT", launcher=mock, windows_dir=r"C:\Windows",
        )
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["reason_code"], "os_launch_error")


if __name__ == "__main__":
    unittest.main()
