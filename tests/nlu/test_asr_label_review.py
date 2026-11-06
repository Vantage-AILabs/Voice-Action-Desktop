
import json
from pathlib import Path

import pytest

from src.nlu.asr_label_review import (
    prepare_asr_review,
    approve_asr_review,
)


ROOT = Path(__file__).resolve().parents[2]

LABELS = json.loads(
    (ROOT / "configs/nlu/desktop_labels.json").read_text(
        encoding="utf-8"
    )
)


def get_reference(text):
    path = ROOT / "tests/data/desktop_nlu_seed.jsonl"

    with path.open(encoding="utf-8") as file:
        records = [json.loads(line) for line in file]

    return next(r for r in records if r["text"] == text)


def make_slot(text, value, slot_type):
    start = text.index(value)
    return {
        "slot_type": slot_type,
        "start": start,
        "end": start + len(value),
        "value": value,
    }


def review(reference, observed, intent, slots, missing=None):
    pending = prepare_asr_review(
        reference, observed, "mock-asr-fixture"
    )

    checked = approve_asr_review(
        pending,
        intent=intent,
        slots=slots,
        missing_fields=missing or [],
        reviewer="test-reviewer",
        labels=LABELS,
    )

    return pending, checked


def test_copy_changed_to_move():
    original = get_reference("Copy notes.txt to Archive")
    observed = "Move notes.txt to Archive"

    pending, checked = review(
        original,
        observed,
        "MOVE_FILE",
        [
            make_slot(observed, "notes.txt", "SOURCE"),
            make_slot(observed, "Archive", "DESTINATION"),
        ],
    )

    assert pending["text_label"] is None
    assert checked["text_label"]["intent"] == "MOVE_FILE"
    assert checked["original_goal"]["intent"] == "COPY_FILE"


def test_negation_lost():
    original = get_reference("Do not move notes.txt")
    observed = "Move notes.txt"

    _, checked = review(
        original,
        observed,
        "MOVE_FILE",
        [make_slot(observed, "notes.txt", "SOURCE")],
        missing=["DESTINATION"],
    )

    assert checked["text_label"]["intent"] == "MOVE_FILE"
    assert checked["original_goal"]["intent"] == "NO_ACTION"


def test_destination_lost():
    original = get_reference("Copy notes.txt to Archive")
    observed = "Copy notes.txt"

    _, checked = review(
        original,
        observed,
        "COPY_FILE",
        [make_slot(observed, "notes.txt", "SOURCE")],
        missing=["DESTINATION"],
    )

    assert checked["text_label"]["missing_fields"] == [
        "DESTINATION"
    ]
    assert checked["original_goal"]["arguments"][
        "destination_id"
    ] == "folder_04"


def test_unreviewed_label_cannot_be_assumed():
    original = get_reference("Copy notes.txt to Archive")

    pending = prepare_asr_review(
        original, "Move notes.txt", "mock-asr-fixture"
    )

    assert pending["label_status"] == "needs_review"
    assert pending["text_label"] is None

    with pytest.raises(ValueError):
        approve_asr_review(
            pending,
            intent="MOVE_FILE",
            slots=[],
            missing_fields=[],
            reviewer="test-reviewer",
            labels=LABELS,
        )
