import unittest
from src.asr.slurp_action_cues import propose_action_spans


def row(text, scenario, action, pos=None):
    words = text.split()
    return dict(slurp_id=1, sentence=text, scenario=scenario, action=action,
        tokens=[dict(id=i, surface=word, lemma=word.lower(),
                     pos=(pos or ['VB'] * len(words))[i]) for i, word in enumerate(words)])


class ActionCueTests(unittest.TestCase):
    def test_separated_particle_does_not_weight_object_pronoun(self):
        result = propose_action_spans(row('turn it down', 'audio', 'volume_down',
                                         ['VB', 'PRP', 'RP']), [])
        self.assertEqual([(s['start'], s['end'], s['text']) for s in result['action_spans']],
                         [(0, 4, 'turn'), (8, 12, 'down')])

    def test_source_polarity_does_not_guess_opposite_particle(self):
        result = propose_action_spans(row('turn on lights', 'iot', 'hue_lightoff',
                                         ['VB', 'RP', 'NNS']), [])
        self.assertEqual(result['action_spans'], [])

    def test_quiet_is_supported_without_a_verb_tag(self):
        result = propose_action_spans(row('olly quiet', 'audio', 'volume_mute',
                                         ['NNP', 'JJ']), [])
        self.assertEqual([s['text'] for s in result['action_spans']], ['quiet'])

    def test_title_inside_entity_is_not_an_extra_action(self):
        result = propose_action_spans(row('play turn on', 'play', 'music',
                                         ['VB', 'VB', 'RP']), [dict(start=5, end=12)])
        self.assertEqual([s['text'] for s in result['action_spans']], ['play'])

    def test_embedded_reading_does_not_become_lightchange_action(self):
        result = propose_action_spans(row('set lighting for reading', 'iot', 'hue_lightchange',
                                         ['VB', 'NN', 'IN', 'VBG']), [])
        self.assertEqual([s['text'] for s in result['action_spans']], ['set'])

    def test_noun_list_in_query_is_not_automatically_a_verb(self):
        result = propose_action_spans(row('what is my list', 'lists', 'query',
                                         ['WP', 'VBZ', 'PRP$', 'NN']), [])
        self.assertEqual(result['action_spans'], [])

    def test_particle_cannot_cross_a_clause_boundary(self):
        result = propose_action_spans(row('turn it then off', 'iot', 'hue_lightoff',
                                         ['VB', 'PRP', 'RB', 'RP']), [])
        self.assertEqual(result['action_spans'], [])

    def test_case_alignment_keeps_original_substring(self):
        data = row('play music', 'play', 'music', ['VB', 'NN'])
        data['tokens'][0]['surface'] = 'Play'
        result = propose_action_spans(data, [])
        self.assertEqual(result['action_spans'][0]['text'], 'play')

    def test_real_annotation_mismatch_is_rejected(self):
        data = row('play music', 'play', 'music', ['VB', 'NN'])
        data['tokens'][0]['surface'] = 'stop'
        with self.assertRaises(ValueError):
            propose_action_spans(data, [])


if __name__ == '__main__':
    unittest.main()
