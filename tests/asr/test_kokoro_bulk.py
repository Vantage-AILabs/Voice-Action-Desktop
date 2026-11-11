import copy
import hashlib
import json
import runpy
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
M = runpy.run_path(str(ROOT / "scripts/asr/generate_kokoro_candidate_audio.py"))
PINS = json.loads((ROOT / "configs/asr/desktop_synthesis_v1.json").read_text())


class KokoroBulkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = []
        review_left = 166
        for part, count in (("upstream_fit",6000),("verifier_reserve",2000),
                            ("model_selection",1000),("temperature",500),("policy",500)):
            for i in range(count):
                identity = f"{part}:{i}"
                voice = PINS["kokoro"]["voice_sets"][part][i % 2]
                priority = hashlib.sha256(("17|" + identity).encode()).hexdigest()
                cls.rows.append({"request_id":identity, "reference_text":"Fixture " + identity,
                    "partition":part, "engine":"kokoro", "preselected_review":review_left > 0,
                    "model_id":PINS["kokoro"]["model_id"], "model_revision":PINS["kokoro"]["revision"],
                    "voice_id":voice, "voice_sha256":PINS["kokoro"]["voice_files"][voice]["sha256"],
                    "language_code":"a", "speed":1.0, "native_sample_rate":24000,
                    "asr_sample_rate":16000, "seed":int(priority[:8],16) % (2**31),
                    "audio_basename":hashlib.sha256(identity.encode()).hexdigest()[:20]})
                review_left -= 1

    def test_exact_partition_and_voice_assignments_required(self):
        M["validate_bulk_queue"](self.rows, PINS)
        for key,value in (("partition","test"),("preselected_review",False),
                          ("seed",-1),("voice_sha256","wrong")):
            rows = copy.deepcopy(self.rows)
            rows[0][key] = value
            with self.assertRaises((AssertionError, KeyError)):
                M["validate_bulk_queue"](rows, PINS)

    def test_duplicate_reference_or_request_rejected(self):
        for field in ("reference_text", "request_id"):
            rows = copy.deepcopy(self.rows)
            rows[1][field] = rows[0][field]
            with self.assertRaises(AssertionError):
                M["validate_bulk_queue"](rows, PINS)


if __name__ == "__main__":
    unittest.main()
