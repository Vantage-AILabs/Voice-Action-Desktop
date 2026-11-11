import copy
import hashlib
import runpy
import tempfile
import unittest
import zipfile
from pathlib import Path

M = runpy.run_path(str(Path(__file__).resolve().parents[2] / "scripts/asr/generate_melo_review.py"))


def queue():
    voices = ("EN-US", "EN-BR", "EN_INDIA", "EN-AU")
    result = []
    for i in range(34):
        identity = f"fixture-{i}"
        priority = hashlib.sha256(("17|" + identity).encode()).hexdigest()
        result.append({"request_id":identity, "audio_basename":hashlib.sha256(identity.encode()).hexdigest()[:20],
            "engine":"melo", "partition":"test", "preselected_review":True,
            "model_id":"myshell-ai/MeloTTS-English",
            "model_revision":"bb4fb7346d566d277ba8c8c7dbfdf6786139b8ef",
            "voice_id":voices[i % 4], "speaker_id":i % 4, "language":"EN",
            "speed":1.0, "native_sample_rate":44100, "asr_sample_rate":16000,
            "sdp_ratio":0.2, "noise_scale":0.6, "noise_scale_w":0.8,
            "seed":int(priority[:8],16) % (2**31)})
    return result


class MeloReviewTests(unittest.TestCase):
    def test_mixed_partition_wrong_style_and_changed_seed_rejected(self):
        rows = queue()
        M["validate_queue"](rows)
        for key, value in (("partition","upstream_fit"), ("preselected_review",False),
                           ("speaker_id",4), ("seed",-1), ("noise_scale",0.5)):
            altered = copy.deepcopy(rows)
            altered[0][key] = value
            with self.assertRaises((AssertionError, KeyError)):
                M["validate_queue"](altered)

    def test_both_waveform_hashes_and_assignments_bound_to_saved_shard(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp) / "source"
            folder.mkdir()
            row = queue()[0]
            raw = b"fixture-waveform"
            hashes = {row["audio_basename"] + suffix:hashlib.sha256(raw).hexdigest()
                      for suffix in ("-44100.wav","-16000.wav")}
            with zipfile.ZipFile(folder / "audio.zip", "w") as archive:
                for name in hashes: archive.writestr(name, raw)
            record = {"assignment":row,"producer_sha256":"producer","audio_sha256":hashes}
            (folder / "records.jsonl").write_bytes(M["encoded"](record))
            M["seal"](folder)
            peer = Path(temp) / "peer"
            restored = M["existing_pair"](folder, peer)
            M["check_records"](restored, [row], "producer")
            with self.assertRaises(AssertionError):
                M["check_records"](peer, [{**row, "reference_text":"different"}], "producer")
            (peer / "audio.zip").write_bytes(b"corrupt")
            with self.assertRaises(AssertionError):
                M["verify"](peer)

    def test_interrupted_staging_preserved_before_retry(self):
        with tempfile.TemporaryDirectory() as temp:
            source, target = Path(temp) / "source", Path(temp) / "target"
            source.mkdir()
            (source / "fixture.json").write_text("{}")
            M["seal"](source)
            incomplete = target.with_name("target.incomplete")
            incomplete.mkdir()
            (incomplete / "partial.bin").write_bytes(b"partial")
            M["sync"](source, target)
            self.assertEqual(M["verify"](source), M["verify"](target))
            self.assertEqual(len(list(Path(temp).glob("target.incomplete.preserved-*/partial.bin"))),1)


if __name__ == "__main__":
    unittest.main()
