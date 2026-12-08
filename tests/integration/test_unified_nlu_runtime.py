"""No-model, no-network, no-OS integration regression tests."""
import json
import unittest
from pathlib import Path

from jsonschema import Draft202012Validator
from src.nlu.unified_runtime import UnifiedNLURuntime, normalize_parser_output
from src.nlu.model_backends import SYSTEM_PROMPT
from src.resolver.er_runtime import Registry, Resolver


class FakeBackend:
    def __init__(self, payload=None, exception=None):
        self.payload = payload
        self.exception = exception
        self.calls = 0
    def predict(self, text):
        self.calls += 1
        if self.exception:
            raise self.exception
        return self.payload


class TestUnifiedRuntime(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.schema = json.loads((Path(__file__).resolve().parents[2] / 'schemas' / 'action_proposal.schema.json').read_text())
        Draft202012Validator.check_schema(cls.schema)
        cls.registry = Registry([
            {'entity_id': 'app_chrome', 'entity_type': 'app', 'name': 'Chrome', 'aliases': [], 'active': True},
            {'entity_id': 'folder_archive', 'entity_type': 'folder', 'name': 'Archive', 'aliases': [], 'active': True},
            {'entity_id': 'file_report', 'entity_type': 'file', 'name': 'report.pdf', 'aliases': [], 'active': True},
            {'entity_id': 'file_report_copy', 'entity_type': 'file', 'name': 'report.pdf', 'aliases': [], 'active': True},
        ], 'er-integration-test')

    def runtime(self, *, qwen=None, distil=None):
        return UnifiedNLURuntime(Resolver(self.registry), qwen=qwen, distilbert=distil)

    def check_proposal(self, result):
        if result['action_proposal']:
            Draft202012Validator(self.schema).validate(result['action_proposal'])
        self.assertFalse(result['execution_authorized'])

    def test_qwen_primary_does_not_invoke_distil(self):
        q = FakeBackend({'intent': 'OPEN_APP', 'slots': [{'role': 'APP', 'value': 'Chrome'}]})
        d = FakeBackend({'intent': 'OOS', 'slots': []})
        out = self.runtime(qwen=q, distil=d).run('Open Chrome', request_id='a')
        self.assertEqual(out['backend'], 'qwen_4b_qlora')
        self.assertEqual(out['action_proposal']['arguments']['app_id'], 'app_chrome')
        self.assertEqual(d.calls, 0)
        self.check_proposal(out)

    def test_qwen_exception_uses_distil(self):
        q = FakeBackend(exception=RuntimeError('cannot allocate CUDA'))
        d = FakeBackend({'intent': 'OPEN_APP', 'slots': [{'role': 'APP', 'value': 'Chrome', 'start': 5, 'end': 11}]})
        out = self.runtime(qwen=q, distil=d).run('Open Chrome', request_id='b')
        self.assertTrue(out['fallback_used'])
        self.assertEqual(out['backend'], 'distilbert_t36')
        self.assertEqual(out['nlu']['slots'][0], {'role':'APP', 'value':'Chrome'})
        self.assertEqual(out['previous_backend_errors'], [{'backend': 'qwen_4b_qlora', 'error_type': 'RuntimeError'}])
        self.check_proposal(out)

    def test_invalid_qwen_slots_trigger_fallback(self):
        q = FakeBackend({'intent': 'OPEN_APP', 'slots': [{'role': 'APP', 'value': 'invented app'}]})
        d = FakeBackend({'intent': 'NO_ACTION', 'slots': []})
        out = self.runtime(qwen=q, distil=d).run('Open Chrome', request_id='c')
        self.assertEqual(out['nlu']['intent'], 'NO_ACTION')
        self.assertEqual(out['next_step'], 'no_execution')
        self.assertTrue(out['fallback_used'])
        self.check_proposal(out)

    def test_two_failed_backends_block(self):
        out = self.runtime(qwen=FakeBackend('not JSON'), distil=FakeBackend(exception=ValueError('bad'))).run('Open Chrome', request_id='d')
        self.assertIsNone(out['action_proposal'])
        self.assertEqual(out['next_step'], 'nlu_unavailable')
        self.check_proposal(out)

    def test_no_backend_fail_closed(self):
        out = self.runtime().run('Open Chrome', request_id='e')
        self.assertEqual(out['next_step'], 'nlu_unavailable')
        self.check_proposal(out)

    def test_valid_oos_never_overruled_by_distil(self):
        d = FakeBackend({'intent': 'OPEN_APP', 'slots': [{'role':'APP', 'value':'Chrome'}]})
        out = self.runtime(qwen=FakeBackend({'intent':'OOS','slots':[]}),distil=d).run('Open Chrome', request_id='f')
        self.assertEqual(out['next_step'], 'no_execution')
        self.assertEqual(d.calls, 0)
        self.check_proposal(out)

    def test_create_folder_without_destination_is_not_executable(self):
        q = FakeBackend({'intent':'CREATE_FOLDER','slots':[{'role':'NEW_NAME','value':'Reports'}]})
        out = self.runtime(qwen=q).run('Create folder Reports', request_id='g')
        self.assertEqual(out['action_proposal']['resolution_status'], 'complete')
        self.assertIsNone(out['action_proposal']['arguments']['destination_id'])
        self.assertEqual(out['next_step'], 'location_policy_or_confirmation_required')
        self.check_proposal(out)

    def test_create_folder_with_destination_resolves(self):
        q = FakeBackend({'intent':'CREATE_FOLDER','slots':[
            {'role':'NEW_NAME','value':'Reports'}, {'role':'DESTINATION','value':'Archive'}]})
        out = self.runtime(qwen=q).run('Create Reports in Archive', request_id='h')
        self.assertEqual(out['action_proposal']['arguments']['destination_id'], 'folder_archive')
        self.assertEqual(out['next_step'], 'verifier_required')
        self.check_proposal(out)

    def test_ambiguous_file_stays_ambiguous(self):
        q = FakeBackend({'intent':'COPY_FILE','slots':[
            {'role':'SOURCE','value':'report.pdf'}, {'role':'DESTINATION','value':'Archive'}]})
        out = self.runtime(qwen=q).run('Copy report.pdf to Archive', request_id='i')
        self.assertEqual(out['action_proposal']['resolution_status'], 'ambiguous')
        self.assertEqual(out['next_step'], 'ambiguous')
        self.check_proposal(out)

    def test_markdown_fence_role_map_normalizes(self):
        raw = '```json\n{"intent":"OPEN_APP","slots":{"app":"Chrome"}}\n```'
        p = normalize_parser_output(raw, 'Open Chrome')
        self.assertEqual(p, {'intent':'OPEN_APP','slots':[{'role':'APP','value':'Chrome'}]})

    def test_duplicate_role_fails_closed(self):
        with self.assertRaises(ValueError):
            normalize_parser_output({'intent':'OPEN_APP','slots':[
                {'role':'APP','value':'Chrome'}, {'role':'APP','value':'Chrome'}]}, 'Open Chrome')

    def test_offset_inconsistency_fails_closed(self):
        with self.assertRaises(ValueError):
            normalize_parser_output({'intent':'OPEN_APP','slots':[
                {'role':'APP','value':'Chrome','start':0,'end':6}]}, 'Open Chrome')

    def test_nonaction_with_slot_fails_closed(self):
        with self.assertRaises(ValueError):
            normalize_parser_output({'intent':'OOS','slots':[{'role':'APP','value':'Chrome'}]}, 'Open Chrome')

    def test_schema_prevents_unallowed_slot(self):
        with self.assertRaises(ValueError):
            normalize_parser_output({'intent':'FIND_FILE','slots':[{'role':'SOURCE','value':'report.pdf'}]}, 'Find report.pdf')

    def test_long_input_rejected(self):
        with self.assertRaises(ValueError):
            self.runtime().run('x'*4097, request_id='long')

    def test_qwen_system_prompt_matches_audited_hash(self):
        import hashlib
        self.assertEqual(hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest(),
                         '962e3e173b21a59776a86eb0c957554d42233c8e89142df994fa346bd4fa808d')


if __name__ == '__main__':
    unittest.main()