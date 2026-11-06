
import json
from pathlib import Path

import pytest

from src.nlu.qwen_extractor import QwenExtractor


ROOT = Path(__file__).resolve().parents[2]
LABELS_PATH = ROOT / "configs/nlu/desktop_labels.json"


class MockBackend:
    def __init__(self, result):
        self.result = result
        self.last_messages = None

    def generate(self, messages):
        self.last_messages = messages
        return self.result


def make_extractor(result):
    if isinstance(result, dict):
        result = json.dumps(result)

    backend = MockBackend(result)
    return QwenExtractor(backend, LABELS_PATH)


def test_valid_copy_command():
    extractor = make_extractor({
        "intent": "COPY_FILE",
        "slots": [
            {"slot_type": "SOURCE", "value": "notes.txt"},
            {"slot_type": "DESTINATION", "value": "Archive"},
        ],
    })

    text = "Copy notes.txt to Archive"
    result = extractor.extract(text)

    assert result["intent"] == "COPY_FILE"
    assert result["missing_fields"] == []

    for slot in result["slots"]:
        assert text[slot["start"]:slot["end"]] == slot["value"]


def test_missing_destination():
    extractor = make_extractor({
        "intent": "COPY_FILE",
        "slots": [
            {"slot_type": "SOURCE", "value": "notes.txt"},
        ],
    })

    result = extractor.extract("Copy notes.txt")

    assert result["missing_fields"] == ["DESTINATION"]


def test_asr_text_overrides_original_goal():
    extractor = make_extractor({
        "intent": "MOVE_FILE",
        "slots": [
            {"slot_type": "SOURCE", "value": "notes.txt"},
        ],
    })

    result = extractor.extract("Move notes.txt")

    assert result["intent"] == "MOVE_FILE"
    assert result["missing_fields"] == ["DESTINATION"]


def test_negated_command():
    extractor = make_extractor({
        "intent": "NO_ACTION",
        "slots": [
            {"slot_type": "SOURCE", "value": "notes.txt"},
        ],
    })

    result = extractor.extract("Do not move notes.txt")

    assert result["intent"] == "NO_ACTION"
    assert result["missing_fields"] == []


def test_invalid_json_rejected():
    extractor = make_extractor("This is not JSON")

    with pytest.raises(ValueError):
        extractor.extract("Open Chrome")


def test_hallucinated_entity_rejected():
    extractor = make_extractor({
        "intent": "OPEN_APP",
        "slots": [
            {"slot_type": "APP", "value": "Firefox"},
        ],
    })

    with pytest.raises(ValueError):
        extractor.extract("Open Chrome")


def test_repeated_name_rejected():
    extractor = make_extractor({
        "intent": "COPY_FILE",
        "slots": [
            {"slot_type": "SOURCE", "value": "report.pdf"},
        ],
    })

    with pytest.raises(ValueError):
        extractor.extract("Copy report.pdf and report.pdf")


def test_extra_fields_rejected():
    extractor = make_extractor({
        "intent": "OPEN_APP",
        "slots": [
            {"slot_type": "APP", "value": "Chrome"},
        ],
        "entity_id": "app_chrome",
    })

    with pytest.raises(ValueError):
        extractor.extract("Open Chrome")


def test_oos_command():
    extractor = make_extractor({
        "intent": "OOS",
        "slots": [],
    })

    result = extractor.extract("What's the weather?")

    assert result["intent"] == "OOS"
    assert result["slots"] == []
