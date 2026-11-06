
import pytest

from scripts.prepare_slurp_nlu import (
    EXPECTED_QUARANTINE_IDS,
    EXPECTED_QUARANTINE_BY_SPLIT,
    align_entities_from_tokens,
    convert_record,
    make_label_config,
    parse_annotation,
)


# ============================================================
# CHARACTER OFFSET TESTS
# ============================================================

def test_character_offsets():
    text = "wake me up at eight o'clock"
    annotated = (
        "wake me up at [time : eight] o'clock"
    )

    slots = parse_annotation(text, annotated)

    assert slots == [{
        "slot_type": "time",
        "start": 14,
        "end": 19,
        "value": "eight",
    }]


def test_repeated_words():
    text = "play jazz then play jazz"
    annotated = (
        "play [genre : jazz] then play [genre : jazz]"
    )

    slots = parse_annotation(text, annotated)

    assert len(slots) == 2

    assert slots[0] == {
        "slot_type": "genre",
        "start": 5,
        "end": 9,
        "value": "jazz",
    }

    assert slots[1] == {
        "slot_type": "genre",
        "start": 20,
        "end": 24,
        "value": "jazz",
    }


# ============================================================
# CAPITALIZATION TESTS
# ============================================================

def test_capitalization_in_slot():
    text = "remind me next sunday"
    annotated = (
        "remind me [date : next Sunday]"
    )

    slots = parse_annotation(text, annotated)

    assert slots == [{
        "slot_type": "date",
        "start": 10,
        "end": 21,
        "value": "next sunday",
    }]


def test_capitalization_outside_slot():
    text = "my weekly plan"
    annotated = "My weekly plan"

    slots = parse_annotation(text, annotated)

    assert slots == []


# ============================================================
# INVALID ANNOTATION TESTS
# ============================================================

def test_spacing_or_spelling_mismatch_rejected():
    text = "food order from grub hub"
    annotated = (
        "food order from [app_name : grubhub]"
    )

    with pytest.raises(
        ValueError,
        match="token-level alignment",
    ):
        parse_annotation(text, annotated)


def test_invalid_annotation_rejected():
    with pytest.raises(ValueError):
        parse_annotation(
            "wake me up at nine",
            "wake me up at [time : eight]",
        )


# ============================================================
# LABEL CONFIG TEST
# ============================================================

def test_label_config():
    records = [{
        "scenario": "alarm",
        "action": "set",
        "entities": [{"type": "time"}],
    }]

    config = make_label_config(records)

    assert config["intents"] == ["alarm_set"]
    assert config["entity_types"] == ["time"]
    assert config["slot_tags"] == [
        "O", "B-time", "I-time"
    ]


# ============================================================
# INTENT MAPPING TEST
# ============================================================

def test_intent_mapping_uses_scenario_action():
    record = {
        "slurp_id": 99,
        "scenario": "play",
        "action": "music",
        "intent": "music",
        "sentence": "play jazz",
        "sentence_annotation": (
            "play [genre : jazz]"
        ),
        "entities": [
            {"type": "genre", "span": [1]}
        ],
    }

    config = make_label_config([record])
    converted = convert_record(
        record, "train", config
    )

    assert (
        converted["text_label"]["intent"]
        == "play_music"
    )

    assert (
        converted["provenance"]["source_intent_field"]
        == "music"
    )

    assert (
        converted["text_label"]["slots"][0]["value"]
        == "jazz"
    )

    assert (
        converted["provenance"]["alignment_method"]
        == "sentence_annotation"
    )


# ============================================================
# TOKEN FALLBACK TESTS
# ============================================================

def test_token_fallback_grubhub_spacing():
    record = {
        "sentence": "food order from grub hub",
        "tokens": [
            {"id": 0, "surface": "food"},
            {"id": 1, "surface": "order"},
            {"id": 2, "surface": "from"},
            {"id": 3, "surface": "grubhub"},
        ],
        "entities": [
            {"span": [3], "type": "app_name"}
        ],
    }

    slots = align_entities_from_tokens(record)

    assert slots == [{
        "slot_type": "app_name",
        "start": 16,
        "end": 24,
        "value": "grub hub",
    }]


def test_token_fallback_hollywood():
    record = {
        "sentence": "go to hollywood",
        "tokens": [
            {"id": 0, "surface": "go"},
            {"id": 1, "surface": "to"},
            {"id": 2, "surface": "hollywood"},
        ],
        "entities": [
            {"span": [2], "type": "place_name"}
        ],
    }

    slots = align_entities_from_tokens(record)

    assert slots == [{
        "slot_type": "place_name",
        "start": 6,
        "end": 15,
        "value": "hollywood",
    }]


def test_fallback_rejects_corrupt_token_source():
    record = {
        "sentence": "go to hollywood",
        "tokens": [
            {"id": 0, "surface": "go"},
            {"id": 1, "surface": "to"},
            {"id": 2, "surface": "hwood"},
        ],
        "entities": [
            {"span": [2], "type": "place_name"}
        ],
    }

    with pytest.raises(
        ValueError,
        match="Token surfaces do not align",
    ):
        align_entities_from_tokens(record)


# ============================================================
# FULL RECORD FALLBACK TEST
# ============================================================

def test_convert_record_with_token_fallback():
    record = {
        "slurp_id": 878,
        "scenario": "takeaway",
        "action": "order",
        "intent": "order",
        "sentence": "food order from grub hub",
        "sentence_annotation": (
            "food order from [app_name : grubhub]"
        ),
        "tokens": [
            {"id": 0, "surface": "food"},
            {"id": 1, "surface": "order"},
            {"id": 2, "surface": "from"},
            {"id": 3, "surface": "grubhub"},
        ],
        "entities": [
            {"span": [3], "type": "app_name"}
        ],
    }

    config = make_label_config([record])
    converted = convert_record(
        record, "train", config
    )

    assert (
        converted["text_label"]["intent"]
        == "takeaway_order"
    )

    assert (
        converted["text_label"]["slots"][0]["value"]
        == "grub hub"
    )

    assert (
        converted["provenance"]["alignment_method"]
        == "source_token_fallback"
    )


# ============================================================
# UNSAFE ANNOTATION MUST BE REJECTED
# ============================================================

def test_pesto_joke_mismatch_is_rejected():
    record = {
        "slurp_id": 13571,
        "scenario": "qa",
        "action": "definition",
        "intent": "qa_definition",
        "sentence": "what does pesto mean",
        "sentence_annotation": (
            "what does [definition_word : joke] mean"
        ),
        "tokens": [
            {"id": 0, "surface": "what"},
            {"id": 1, "surface": "does"},
            {"id": 2, "surface": "joke"},
            {"id": 3, "surface": "mean"},
        ],
        "entities": [
            {
                "span": [2],
                "type": "definition_word",
            }
        ],
    }

    config = make_label_config([record])

    with pytest.raises(
        ValueError,
        match="Token surfaces do not align",
    ):
        convert_record(record, "train", config)


# ============================================================
# FIXED QUARANTINE POLICY TEST
# ============================================================

def test_quarantine_policy_matches_audit():
    assert len(EXPECTED_QUARANTINE_IDS) == 57

    assert EXPECTED_QUARANTINE_BY_SPLIT == {
        "train": 43,
        "devel": 3,
        "test": 11,
    }

    assert sum(
        EXPECTED_QUARANTINE_BY_SPLIT.values()
    ) == len(EXPECTED_QUARANTINE_IDS)

    assert 13571 in EXPECTED_QUARANTINE_IDS
    assert 11542 in EXPECTED_QUARANTINE_IDS
    assert 12607 in EXPECTED_QUARANTINE_IDS
