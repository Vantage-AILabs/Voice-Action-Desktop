"""T36 retrain preparation is self-contained, label-safe and does not run GPU in CI."""
from collections import Counter, defaultdict
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.t36_hard_negative_data import (
    FAMILIES, PROVENANCE, generate, _sample, _read_existing, sha256,
)
from scripts.t36_targeted_retrain import _encode_rows, load_jsonl


def test_new_t36_hard_negative_train_dev_holdout_are_family_disjoint():
    part = generate()
    families = defaultdict(set)
    texts = defaultdict(set)
    for split, records in part.items():
        assert records
        kinds = Counter(r["text_label"]["intent"] for r in records)
        assert kinds["NO_ACTION"] > 0 and kinds["OOS"] > 0 and kinds["OPEN_APP"] > 0
        for r in records:
            families[r["family_id"]].add(split)
            assert r["partition"] == split
            assert r["provenance"]["generator"] == PROVENANCE
            assert r["provenance"]["source_is_real_audio"] is False
            assert r["label_status"] == "synthetic_gold"
            assert r["text"] == r["reference_text"]
            assert r["text_label"]["intent"] in FAMILIES[split]
            if r["text_label"]["intent"] in {"NO_ACTION", "OOS"}:
                assert r["text_label"]["slots"] == []
            else:
                for span in r["text_label"]["slots"]:
                    assert r["text"][span["start"]:span["end"]] == span["value"]
            texts[split].add(r["text"].casefold())
    assert all(len(v) == 1 for v in families.values())
    assert not (texts["train"] & texts["dev"])
    assert not (texts["train"] & texts["holdout"])
    assert not (texts["dev"] & texts["holdout"])
    assert generate() == part


def test_hard_negative_training_cannot_relabel_original_or_pretend_real_audio():
    ex = _sample("Do not launch {app}.", "NO_ACTION",
                 family_id="synthetic-train", split="train", index=0, seed=123)
    assert ex["text_label"] == {"intent": "NO_ACTION", "slots": [], "missing_fields": []}
    other = _sample("Open {app} now.", "OPEN_APP",
                    family_id="synthetic-contrast", split="train", index=1, seed=88)
    assert other["text_label"]["slots"][0]["slot_type"] == "APP"


def test_original_file_requires_trusted_hash_and_count(tmp_path):
    file = tmp_path / "old.jsonl"
    file.write_text(json.dumps({"text": "hello", "reference_text": "hello",
        "text_label": {"intent": "OOS", "slots": []}}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        _read_existing(file, expected_sha="not-the-original", expected_count=1)
    assert len(_read_existing(file, expected_sha=sha256(file), expected_count=1)) == 1
    with pytest.raises(ValueError, match="Expected 2"):
        _read_existing(file, expected_sha=sha256(file), expected_count=2)


class FakeEncoding(dict):
    pass


class FakeTokenizer:
    pad_token_id = 0
    is_fast = True
    def __call__(self, text, **kwargs):
        # Simple 1-char subwords for fully deterministic offset checks.
        return FakeEncoding({
            "input_ids": [101] + list(range(10, 10 + len(text))) + [102],
            "offset_mapping": [(0, 0)] + [(i, i + 1) for i in range(len(text))]
                              + [(0, 0)],
        })


def test_bio_alignment_matches_original_t36_contract():
    rows = [
        {"text": "Open Paint", "text_label": {"intent": "OPEN_APP", "slots": [
            {"slot_type": "APP", "start": 5, "end": 10, "value": "Paint"}]}},
        {"text": "Stop now", "text_label": {"intent": "NO_ACTION", "slots": []}},
    ]
    bio = {"O": 0, "B-APP": 1, "I-APP": 2}
    encoded = _encode_rows(rows, FakeTokenizer(), bio, {"OPEN_APP": 0, "NO_ACTION": 1})
    assert encoded[0]["bio_labels"][6:11] == [1, 2, 2, 2, 2]
    assert all(v in (-100, 0) for v in encoded[1]["bio_labels"])
    rows[0]["text_label"]["slots"][0]["value"] = "Wrong"
    with pytest.raises(ValueError, match="Invalid or overlapping"):
        _encode_rows(rows, FakeTokenizer(), bio, {"OPEN_APP": 0, "NO_ACTION": 1})
