import tempfile
import unittest
import wave
from pathlib import Path
from src.asr.pilot import AudioRecord, adapt_segments, critical_mask, inspect_audio, smoke


class PilotTests(unittest.TestCase):
    def setUp(self):
        self.audio = AudioRecord('fixture', 16000, 1, 2, 64000, 4)

    def test_duration_weighted_scores(self):
        result, evidence = adapt_segments('r', self.audio, [
            dict(start=0, end=1, text='Copy ', avg_logprob=-1.0, no_speech_prob=0.1),
            dict(start=1, end=4, text='report.pdf', avg_logprob=-0.2, no_speech_prob=0.3)], 'test')
        self.assertAlmostEqual(result.avg_logprob, -0.4)
        self.assertEqual(result.no_speech_prob, 0.3)
        self.assertIsNone(result.critical_word_confidence)
        self.assertEqual(result.recognized_text, 'Copy report.pdf')
        self.assertEqual(len(evidence['segments']), 2)

    def test_missing_score_is_not_zero(self):
        result, _ = adapt_segments('r', self.audio, [dict(start=0, end=1, text='a', avg_logprob=-1),
                                                  dict(start=1, end=2, text='b')], 'test')
        self.assertIsNone(result.avg_logprob)
        self.assertIsNone(result.no_speech_prob)

    def test_no_segments_not_success(self):
        result, _ = adapt_segments('r', self.audio, [], 'test')
        self.assertEqual(result.status, 'no_usable_speech')
        self.assertEqual(result.recognized_text, '')

    def test_invalid_backend_evidence(self):
        for extras in [dict(start=2,end=1), dict(start=0,end=5), dict(avg_logprob=float('nan')),
                       dict(no_speech_prob=2), dict(no_speech_prob=True)]:
            row = dict(start=0,end=1,text='test');row.update(extras)
            with self.subTest(extras=extras), self.assertRaises(ValueError):
                adapt_segments('r', self.audio, [row], 'test')

    def test_mask_uses_original_unicode_positions_and_union(self):
        text='Do not move café.pdf'
        offsets=[(0,0),(0,2),(2,6),(6,11),(11,16),(16,20),(0,0)]
        self.assertEqual(critical_mask(text,offsets,[(3,6),(7,11),(12,20),(12,16)]),[0,0,1,1,1,1,0])
        self.assertEqual(critical_mask(text,offsets,[]),[0]*7)

    def test_invalid_spans_fail(self):
        with self.assertRaises(ValueError): critical_mask('copy',[(0,4)],[(1,8)])
        with self.assertRaises(ValueError): critical_mask('copy',[(0,7)],[])

    def test_wav_integrity_and_limits(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'fixture.wav'
            def write(rate,channels,frames):
                with wave.open(str(path),'wb') as w:
                    w.setnchannels(channels);w.setsampwidth(2);w.setframerate(rate)
                    w.writeframes(b'\0\0'*frames*channels)
            write(16000,1,1600)
            record=inspect_audio(path)
            self.assertEqual(record.duration_s,0.1)
            self.assertEqual(len(record.sha256),64)
            for rate,channels,frames in [(8000,1,800),(16000,2,1600),(16000,1,0),(16000,1,160001)]:
                write(rate,channels,frames)
                with self.assertRaises(ValueError): inspect_audio(path)

    def test_smoke_marks_mock_and_controls(self):
        payload=smoke('fixture')
        self.assertEqual(payload['record_kind'],'mock_fixture_not_model_output')
        self.assertEqual(payload['mask_example']['mask'],[0,1,1,1,0,1,0])


if __name__ == '__main__': unittest.main()
