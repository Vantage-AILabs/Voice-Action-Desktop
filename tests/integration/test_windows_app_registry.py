"""Offline tests: no Windows access, model download, or actual app launch."""
import json
import tempfile
import unittest
from pathlib import Path

from src.integration.windows_apps import (
    build_registry, load_registry, parse_start_apps_json, save_registry,
)
from src.resolver.er_runtime import Registry, Resolver


APPS = [
    {"Name": "ChatGPT", "AppID": "OpenAI.Codex_2p2nqsd0c76g0!App"},
    {"Name": "ChatGPT Classic", "AppID": "OpenAI.ChatGPT-Desktop_2p2nqsd0c76g0!ChatGPT"},
    {"Name": "Google Chrome", "AppID": "Chrome"},
    {"Name": "Visual Studio Code", "AppID": "Microsoft.VisualStudioCode"},
]


class WindowsAppsTests(unittest.TestCase):
    def setUp(self):
        self.apps = parse_start_apps_json(json.dumps(APPS))

    def test_single_object_and_list_supported(self):
        self.assertEqual(len(parse_start_apps_json(json.dumps(APPS[0]))), 1)
        self.assertEqual(len(self.apps), 4)

    def test_bad_and_duplicate_entries_ignored(self):
        raw = json.dumps([APPS[0], APPS[0], {"Name": "", "AppID": "blank"},
                          {"Name": "Bad\nName", "AppID": "invalid"}])
        self.assertEqual(len(parse_start_apps_json(raw)), 1)

    def test_discovery_alone_never_approves(self):
        result = build_registry(self.apps)
        self.assertEqual(result["entities"], [])
        self.assertEqual(result["registry_kind"], "windows_startapps_approved_v1")

    def test_spoken_chat_gpt_and_chrome_resolve_when_approved(self):
        result = build_registry(
            self.apps, approve_names=["ChatGPT", "Google Chrome"],
            custom_aliases={"Google Chrome": ["Chrome"]},
        )
        registry = Registry(result["entities"], result["workspace_version"])
        self.assertEqual(len(registry.exact_ids("chat gpt", "app")), 1)
        self.assertEqual(len(registry.exact_ids("chrome", "app")), 1)
        self.assertEqual(len(registry.records), 2)
        draft, evidence = Resolver(registry).resolve_action({
            "intent": "OPEN_APP", "slots": [{"role": "APP", "value": "chat gpt"}],
        }, request_id="voice-check")
        self.assertEqual(draft["resolution_status"], "complete")
        self.assertEqual(draft["arguments"]["app_id"], registry.exact_ids("chat gpt", "app")[0])
        self.assertEqual(evidence["entity_lookups"][0]["method"], "exact")

    def test_classic_is_distinct_and_not_autoapproved(self):
        result = build_registry(self.apps, approve_names=["ChatGPT"])
        self.assertEqual([x["name"] for x in result["entities"]], ["ChatGPT"])
        self.assertEqual(result["entities"][0]["windows_app_id"], APPS[0]["AppID"])

    def test_refresh_does_not_autoapprove_new_install(self):
        first = build_registry(self.apps[:2], approve_names=["ChatGPT"])
        refreshed = build_registry(self.apps, previous=first)
        self.assertEqual(refreshed, first)

    def test_uninstalled_id_cannot_stay_active(self):
        first = build_registry(self.apps, approve_names=["ChatGPT", "Google Chrome"])
        available = [e for e in self.apps if e["Name"] != "ChatGPT"]
        refreshed = build_registry(available, previous=first)
        self.assertEqual([e["name"] for e in refreshed["entities"]], ["Google Chrome"])
        self.assertNotEqual(refreshed["workspace_version"], first["workspace_version"])

    def test_two_identical_names_are_ambiguous(self):
        dupe = [{"Name": "Photos", "AppID": "photos.a"},
                {"Name": "Photos", "AppID": "photos.b"}]
        with self.assertRaisesRegex(ValueError, "2 matches"):
            build_registry(dupe, approve_names=["Photos"])

    def test_tampered_app_identity_is_rejected(self):
        previous = build_registry(self.apps, approve_names=["ChatGPT"])
        previous["entities"][0]["entity_id"] = "modified"
        with self.assertRaisesRegex(ValueError, "mismatch"):
            build_registry(self.apps, previous=previous)

    def test_cannot_add_alias_to_unapproved_app(self):
        with self.assertRaisesRegex(ValueError, "Aliases must"):
            build_registry(self.apps, approve_names=["Google Chrome"],
                           custom_aliases={"ChatGPT": ["chat gpt"]})

    def test_local_file_round_trip_and_revoke(self):
        result = build_registry(self.apps, approve_names=["ChatGPT", "Google Chrome"])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "approved_apps.json"
            save_registry(result, path)
            self.assertEqual(load_registry(path), result)
            revised = build_registry(self.apps, previous=load_registry(path),
                                     revoke_names=["ChatGPT"])
            self.assertEqual([e["name"] for e in revised["entities"]], ["Google Chrome"])

    def test_existing_approval_remains_stable_with_refresh(self):
        first = build_registry(self.apps, approve_names=["ChatGPT"])
        second = build_registry(self.apps, previous=first)
        self.assertEqual(first["workspace_version"], second["workspace_version"])
        self.assertEqual(first["entities"], second["entities"])


if __name__ == "__main__":
    unittest.main()
