"""Offline contract tests for batch report and ASR input; no GPU required."""
from pathlib import Path
import json
import tempfile
import unittest
from scripts.run_batch_v33 import batch_summary, load_cases, summarize_case


class BatchV33Tests(unittest.TestCase):
    def test_fixture_exact_does_not_count_missing_intent(self):
        base = {'nlu_result': {'nlu': None, 'backend': None},
                'execution_authorized': False}
        case = {'expected_intent': 'OPEN_APP',
                'expected_slots': [{'role': 'APP', 'value': 'Notepad'}]}
        row = summarize_case(base, case_id='a', text='Open Notepad',
                             expected=case, elapsed_s=.1, source='text')
        self.assertFalse(row['fixture_exact'])
        summary = batch_summary([row])
        self.assertEqual(summary['fixture_exact_count'], 0)
        self.assertEqual(summary['nlu_failed_count'], 1)

    def test_valid_prediction_and_safety(self):
        result = {'nlu_result': {
            'backend': 'qwen_4b_qlora', 'nlu': {'intent': 'OPEN_APP',
                'slots': [{'role': 'APP', 'value': 'Notepad'}]}},
            'action_proposal': {'resolution_status': 'complete'},
            'verifier_result': {'q_sem': .9, 'q_task': .8},
            'verifier_state': 'research_dual_calibrated',
            'research_v33': {'route': 'review_high_scoring'},
            'decision': {'route': 'reject'}, 'execution_authorized': False}
        case = {'expected_intent': 'OPEN_APP',
                'expected_slots': [{'role': 'APP', 'value': 'Notepad'}]}
        row = summarize_case(result, case_id='a', text='Open Notepad', expected=case,
                             elapsed_s=.2, source='text')
        self.assertTrue(row['fixture_exact'])
        self.assertEqual(batch_summary([row])['fixture_exact_count'], 1)
        result['execution_authorized'] = True
        with self.assertRaises(RuntimeError):
            summarize_case(result, case_id='a', text='Open Notepad', expected=case,
                           elapsed_s=.2, source='text')

    def test_unlabeled_asr_excluded_from_fixture_accuracy(self):
        result = {'nlu_result': {'nlu': {'intent': 'OOS', 'slots': []},
                                 'backend': 'qwen_4b_qlora'},
                  'execution_authorized': False}
        row = summarize_case(result, case_id='mic', text='Help', expected=None,
                             elapsed_s=.1, source='asr')
        self.assertIsNone(row['fixture_exact'])
        self.assertIsNone(batch_summary([row])['fixture_exact_fraction'])

    def test_cases_schema(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'cases.json'
            path.write_text(json.dumps([{'id':'a', 'text':'Open Notepad',
                'expected_intent':'OPEN_APP', 'expected_slots':[{'role':'APP','value':'Notepad'}]}]))
            self.assertEqual(len(load_cases(path)), 1)
            path.write_text(json.dumps([{'id':'a','text':'x','expected_intent':'OOS','expected_slots':[]},
                                        {'id':'a','text':'y','expected_intent':'OOS','expected_slots':[]}]))
            with self.assertRaises(ValueError):
                load_cases(path)


if __name__ == '__main__':
    unittest.main()