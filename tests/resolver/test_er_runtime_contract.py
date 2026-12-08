"""Regression checks for the desktop NLU -> entity resolver role contract.

Run: python -m unittest discover -s tests/resolver -p 'test_er_runtime_contract.py' -v
This module never launches apps or modifies filesystem entities.
"""
import json
import unittest
from pathlib import Path

from jsonschema import Draft202012Validator
from src.resolver.er_runtime import Registry, Resolver


class TestCreateFolderContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        entities = [
            {'entity_id': 'folder_archive', 'entity_type': 'folder', 'name': 'Archive', 'aliases': ['old files'], 'active': True},
            {'entity_id': 'folder_shared_a', 'entity_type': 'folder', 'name': 'Shared', 'aliases': [], 'active': True},
            {'entity_id': 'folder_shared_b', 'entity_type': 'folder', 'name': 'Shared', 'aliases': [], 'active': True},
            {'entity_id': 'file_report', 'entity_type': 'file', 'name': 'report.pdf', 'aliases': [], 'active': True},
        ]
        cls.resolver = Resolver(Registry(entities, 'er-test-001'))
        schema_path = Path(__file__).resolve().parents[2] / 'schemas' / 'action_proposal.schema.json'
        cls.schema = json.loads(schema_path.read_text(encoding='utf-8'))
        Draft202012Validator.check_schema(cls.schema)

    def propose(self, intent, *slot_pairs):
        slots = [{'role': role, 'value': value} for role, value in slot_pairs]
        return self.resolver.resolve_action({'intent': intent, 'slots': slots})[0]

    def assert_schema_valid(self, proposal):
        Draft202012Validator(self.schema).validate(proposal)

    def test_name_only_can_be_resolved_with_null_destination(self):
        proposal = self.propose('CREATE_FOLDER', ('NEW_NAME', 'New Reports'))
        self.assertEqual(proposal['resolution_status'], 'complete')
        self.assertEqual(proposal['arguments']['new_name'], 'New Reports')
        self.assertIsNone(proposal['arguments']['destination_id'])
        self.assertEqual(proposal['missing_fields'], [])
        self.assert_schema_valid(proposal)

    def test_supplied_optional_destination_is_resolved(self):
        proposal = self.propose('CREATE_FOLDER', ('NEW_NAME', 'New Reports'), ('DESTINATION', 'Archive'))
        self.assertEqual(proposal['resolution_status'], 'complete')
        self.assertEqual(proposal['arguments']['destination_id'], 'folder_archive')
        self.assert_schema_valid(proposal)

    def test_unknown_optional_destination_is_not_silently_ignored(self):
        proposal = self.propose('CREATE_FOLDER', ('NEW_NAME', 'New Reports'), ('DESTINATION', 'Unknown Place'))
        self.assertEqual(proposal['resolution_status'], 'missing_fields')
        self.assertIn('destination_id', proposal['missing_fields'])
        self.assertIsNone(proposal['arguments']['destination_id'])
        self.assert_schema_valid(proposal)

    def test_ambiguous_optional_destination_requires_selection(self):
        proposal = self.propose('CREATE_FOLDER', ('NEW_NAME', 'New Reports'), ('DESTINATION', 'Shared'))
        self.assertEqual(proposal['resolution_status'], 'ambiguous')
        self.assertEqual(proposal['ambiguities'][0]['field'], 'destination_id')
        self.assertEqual(set(proposal['ambiguities'][0]['candidate_ids']),
                         {'folder_shared_a', 'folder_shared_b'})
        self.assert_schema_valid(proposal)

    def test_missing_required_new_name(self):
        proposal = self.propose('CREATE_FOLDER', ('DESTINATION', 'Archive'))
        self.assertEqual(proposal['resolution_status'], 'missing_fields')
        self.assertIn('new_name', proposal['missing_fields'])
        self.assertEqual(proposal['arguments']['destination_id'], 'folder_archive')
        self.assert_schema_valid(proposal)

    def test_invalid_windows_name_is_rejected(self):
        proposal = self.propose('CREATE_FOLDER', ('NEW_NAME', 'CON'))
        self.assertEqual(proposal['resolution_status'], 'invalid')
        self.assert_schema_valid(proposal)

    def test_unknown_role_rejected(self):
        proposal = self.propose('CREATE_FOLDER', ('NEW_NAME', 'Reports'), ('SOURCE', 'report.pdf'))
        self.assertEqual(proposal['resolution_status'], 'invalid')
        self.assert_schema_valid(proposal)

    def test_copy_still_requires_destination(self):
        proposal = self.propose('COPY_FILE', ('SOURCE', 'report.pdf'))
        self.assertEqual(proposal['resolution_status'], 'missing_fields')
        self.assertIn('destination_id', proposal['missing_fields'])
        self.assert_schema_valid(proposal)

    def test_no_action_is_unchanged(self):
        proposal = self.propose('NO_ACTION')
        self.assertEqual(proposal['resolution_status'], 'no_action')
        self.assert_schema_valid(proposal)


if __name__ == '__main__':
    unittest.main()
