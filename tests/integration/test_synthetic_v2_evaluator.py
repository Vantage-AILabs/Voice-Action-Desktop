"""Lightweight pre-flight integrity tests, no GPU or model loading."""
import unittest
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from scripts.evaluate_synthetic_v2 import load_dataset, rows, build_registry, serialize_candidate

ROOT = Path('data/synthetic/Voice_Assistant_Dataset_V2')


class SyntheticV2EvaluatorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = load_dataset(ROOT)
        cls.goals = list(rows(ROOT / 'original_goals.jsonl'))
        cls.pairs = list(rows(ROOT / 'semantic_pairs.jsonl'))
        cls.dialogues = list(rows(ROOT / 'dialogue_cases.jsonl'))

    def test_full_dataset_counts_and_all_paraphrases(self):
        self.assertEqual(len(self.goals), 1520)
        self.assertEqual(sum(len(g['reference_text_variants']) for g in self.goals), 3040)
        self.assertEqual(len(self.pairs), 6080)
        self.assertEqual(len(self.dialogues), 360)

    def test_semantic_labels_and_identity(self):
        self.assertEqual(Counter(x['y_sem'] for x in self.pairs), {0: 3040, 1: 3040})
        self.assertEqual(len({x['pair_id'] for x in self.pairs}), 6080)
        self.assertTrue(all(x['q_task'] is None for x in self.pairs))
        self.assertTrue(all(not x['calibration_deployment_eligible'] for x in self.pairs))

    def test_synthetic_registry_has_no_real_windows_ids(self):
        with TemporaryDirectory() as temp:
            path = build_registry(self.goals, Path(temp))
            import json
            registry = json.loads(path.read_text(encoding='utf-8'))
            self.assertEqual(registry['registry_kind'], 'evaluation_only_never_execute')
            self.assertGreater(len(registry['entities']), 100)
            self.assertTrue(all('windows_app_id' not in e for e in registry['entities']))
            self.assertEqual(len({e['entity_id'] for e in registry['entities']}),
                             len(registry['entities']))

    def test_semantic_uses_actual_candidate_pair_fields(self):
        import json
        encoded = serialize_candidate(self.pairs[0])
        parsed = json.loads(encoded.removeprefix('Desktop proposal: '))
        self.assertEqual(parsed['intent'], self.pairs[0]['candidate_intent'])
        self.assertEqual(parsed['slots'], self.pairs[0]['candidate_slots'])


if __name__ == '__main__':
    unittest.main()
