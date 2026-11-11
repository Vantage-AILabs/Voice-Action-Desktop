import hashlib
import io
import json
import runpy
import tempfile
import unittest
import wave
import zipfile
from pathlib import Path

MODULE = runpy.run_path(str(Path(__file__).resolve().parents[2] / "scripts/asr/generate_kokoro_review.py"))


class KokoroReviewStorageTests(unittest.TestCase):
    def fixture(self, folder):
        folder.mkdir()
        row = {"request_id": "fixture", "voice_id": "af_heart", "audio_basename": "fixture"}
        data = io.BytesIO()
        with wave.open(data, "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(16000)
            wav.writeframes(b"\x01\x00" * 160)
        raw = data.getvalue()
        records = [{"assignment": row, "producer_sha256": "producer", "audio_sha256": {
            "fixture-24k.wav": hashlib.sha256(raw).hexdigest(),
            "fixture-16k.wav": hashlib.sha256(raw).hexdigest()}}]
        with zipfile.ZipFile(folder / "audio.zip", "w") as archive:
            for name in records[0]["audio_sha256"]:
                archive.writestr(name, raw)
        (folder / "records.jsonl").write_bytes(MODULE["encoded"](records[0]))
        MODULE["seal"](folder)
        return row

    def test_restore_missing_peer_without_regenerating(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            row = self.fixture(root / "left")
            recovered = MODULE["existing_pair"](root / "left", root / "right")
            self.assertEqual(MODULE["check_records"](recovered, [row], "producer")[0]["assignment"], row)
            self.assertEqual(MODULE["verify"](root / "left"), MODULE["verify"](root / "right"))

    def test_incomplete_copy_is_preserved_then_repaired(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.fixture(root / "source")
            incomplete = root / "target.incomplete"
            incomplete.mkdir()
            (incomplete / "partial.bin").write_bytes(b"interrupted")
            MODULE["sync"](root / "source", root / "target")
            self.assertTrue(list(root.glob("target.incomplete.preserved-*/partial.bin")))
            self.assertEqual(MODULE["verify"](root / "source"), MODULE["verify"](root / "target"))

    def test_corruption_and_wrong_assignment_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            row = self.fixture(root / "source")
            with self.assertRaises(AssertionError):
                MODULE["check_records"](root / "source", [{**row, "voice_id": "other"}], "producer")
            path = root / "source/audio.zip"
            raw = path.read_bytes()
            path.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
            with self.assertRaises(AssertionError):
                MODULE["verify"](root / "source")


if __name__ == "__main__":
    unittest.main()
