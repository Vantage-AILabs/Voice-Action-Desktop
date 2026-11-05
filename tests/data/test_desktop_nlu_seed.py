
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "tests/data/desktop_nlu_seed.jsonl"
LABELS_PATH = ROOT / "configs/nlu/desktop_labels.json"


def load_data():
    with DATA_PATH.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def test_all_intents_covered():
    records = load_data()
    labels = json.loads(LABELS_PATH.read_text(encoding="utf-8"))

    actual = {r["text_label"]["intent"] for r in records}

    assert len(records) == 10
    assert actual == set(labels["intents"])


def test_character_spans_and_ids():
    records = load_data()
    ids = [r["record_id"] for r in records]

    assert len(ids) == len(set(ids))

    for record in records:
        text = record["text"]

        assert record["reference_text"] == text
        assert record["text_source"] == "reference"
        assert record["partition"] is None

        for slot in record["text_label"]["slots"]:
            assert text[slot["start"]:slot["end"]] == slot["value"]

        for span in record["critical_spans"]:
            assert text[span["start"]:span["end"]] == span["value"]


def test_special_cases():
    records = load_data()

    missing = next(
        r for r in records if r["text"] == "Copy notes.txt"
    )
    ambiguous = next(
        r for r in records
        if r["text"] == "Move report.pdf to Archive"
    )

    assert missing["text_label"]["missing_fields"] == ["DESTINATION"]
    assert missing["original_goal"]["arguments"]["destination_id"] is None

    assert len(ambiguous["offline_scoring"]["relevant_ids"]) == 2
    assert ambiguous["original_goal"]["arguments"]["source_id"] is None
