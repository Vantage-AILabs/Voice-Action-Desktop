
import pytest

from scripts.audit_slurp_bio_alignment import (
    align_gold_to_tokens,
    validate_record,
)


TAGS = [
    "O",
    "B-APP",
    "I-APP",
    "B-SOURCE",
    "I-SOURCE",
    "B-person",
    "I-person",
]

TAG_TO_ID = {
    tag: index
    for index, tag in enumerate(TAGS)
}


# ============================================================
# BASIC ALIGNMENT
# ============================================================

def test_simple_entity_alignment():
    text = "Open Chrome"

    slots = [{
        "slot_type": "APP",
        "start": 5,
        "end": 11,
        "value": "Chrome",
    }]

    offsets = [
        (0, 0),
        (0, 4),
        (5, 11),
        (0, 0),
    ]

    result = align_gold_to_tokens(
        text, slots, offsets, TAG_TO_ID
    )

    assert result["issues"] == []
    assert result["label_ids"] == [
        -100,
        TAG_TO_ID["O"],
        TAG_TO_ID["B-APP"],
        -100,
    ]


# ============================================================
# SUBWORD ALIGNMENT
# ============================================================

def test_entity_split_into_subwords():
    text = "Open Chrome"

    slots = [{
        "slot_type": "APP",
        "start": 5,
        "end": 11,
        "value": "Chrome",
    }]

    offsets = [
        (0, 0),
        (0, 4),
        (5, 8),
        (8, 11),
        (0, 0),
    ]

    result = align_gold_to_tokens(
        text, slots, offsets, TAG_TO_ID
    )

    assert result["issues"] == []
    assert result["label_ids"] == [
        -100,
        TAG_TO_ID["O"],
        TAG_TO_ID["B-APP"],
        TAG_TO_ID["I-APP"],
        -100,
    ]


# ============================================================
# REPEATED ENTITIES
# ============================================================

def test_repeated_entity_type_gets_two_b_tags():
    text = "a.txt b.txt"

    slots = [
        {
            "slot_type": "SOURCE",
            "start": 0,
            "end": 5,
            "value": "a.txt",
        },
        {
            "slot_type": "SOURCE",
            "start": 6,
            "end": 11,
            "value": "b.txt",
        },
    ]

    offsets = [
        (0, 0),
        (0, 5),
        (6, 11),
        (0, 0),
    ]

    result = align_gold_to_tokens(
        text, slots, offsets, TAG_TO_ID
    )

    assert result["issues"] == []
    assert result["label_ids"][1:3] == [
        TAG_TO_ID["B-SOURCE"],
        TAG_TO_ID["B-SOURCE"],
    ]


# ============================================================
# DEBERTA LEADING WHITESPACE
# ============================================================

def test_deberta_leading_space_is_accepted():
    text = "Open Chrome"

    slots = [{
        "slot_type": "APP",
        "start": 5,
        "end": 11,
        "value": "Chrome",
    }]

    offsets = [
        (0, 0),
        (0, 4),
        (4, 11),
        (0, 0),
    ]

    result = align_gold_to_tokens(
        text, slots, offsets, TAG_TO_ID
    )

    assert result["issues"] == []
    assert result["label_ids"] == [
        -100,
        TAG_TO_ID["O"],
        TAG_TO_ID["B-APP"],
        -100,
    ]
    assert result["whitespace_adjusted_tokens"] == 1


# ============================================================
# DEBERTA WHITESPACE + SUBWORDS
# ============================================================

def test_deberta_space_and_subwords():
    text = "Open Chrome"

    slots = [{
        "slot_type": "APP",
        "start": 5,
        "end": 11,
        "value": "Chrome",
    }]

    offsets = [
        (0, 0),
        (0, 4),
        (4, 8),
        (8, 11),
        (0, 0),
    ]

    result = align_gold_to_tokens(
        text, slots, offsets, TAG_TO_ID
    )

    assert result["issues"] == []
    assert result["label_ids"][2:4] == [
        TAG_TO_ID["B-APP"],
        TAG_TO_ID["I-APP"],
    ]


# ============================================================
# TRAILING WHITESPACE
# ============================================================

def test_trailing_space_is_accepted():
    text = "Open Chrome now"

    slots = [{
        "slot_type": "APP",
        "start": 5,
        "end": 11,
        "value": "Chrome",
    }]

    offsets = [
        (0, 0),
        (0, 4),
        (5, 12),
        (12, 15),
        (0, 0),
    ]

    result = align_gold_to_tokens(
        text, slots, offsets, TAG_TO_ID
    )

    assert result["issues"] == []
    assert result["label_ids"][2] == (
        TAG_TO_ID["B-APP"]
    )


# ============================================================
# WHITESPACE-ONLY TOKEN
# ============================================================

def test_whitespace_only_token_is_ignored():
    text = "Open Chrome"

    slots = [{
        "slot_type": "APP",
        "start": 5,
        "end": 11,
        "value": "Chrome",
    }]

    offsets = [
        (0, 0),
        (0, 4),
        (4, 5),
        (5, 11),
        (0, 0),
    ]

    result = align_gold_to_tokens(
        text, slots, offsets, TAG_TO_ID
    )

    assert result["issues"] == []
    assert result["label_ids"][2] == -100
    assert result["label_ids"][3] == (
        TAG_TO_ID["B-APP"]
    )
    assert result["whitespace_only_tokens"] == 1


# ============================================================
# GENUINE BOUNDARY CROSSING
# ============================================================

def test_crossing_entity_boundary_detected():
    text = "Open Chrome"

    slots = [{
        "slot_type": "APP",
        "start": 5,
        "end": 11,
        "value": "Chrome",
    }]

    offsets = [
        (0, 0),
        (0, 6),
        (6, 11),
        (0, 0),
    ]

    result = align_gold_to_tokens(
        text, slots, offsets, TAG_TO_ID
    )

    assert "boundary_crossing" in result["issues"]
    assert (
        "incomplete_entity_coverage"
        in result["issues"]
    )


# ============================================================
# UNCOVERED ENTITY
# ============================================================

def test_uncovered_entity_detected():
    text = "Open Chrome"

    slots = [{
        "slot_type": "APP",
        "start": 5,
        "end": 11,
        "value": "Chrome",
    }]

    offsets = [
        (0, 0),
        (0, 4),
        (0, 0),
    ]

    result = align_gold_to_tokens(
        text, slots, offsets, TAG_TO_ID
    )

    assert "uncovered_entity" in result["issues"]


# ============================================================
# OVERLENGTH
# ============================================================

def test_overlength_detected():
    result = align_gold_to_tokens(
        text="Open Chrome",
        slots=[],
        offsets=[
            (0, 0),
            (0, 4),
            (5, 11),
            (0, 0),
        ],
        tag_to_id=TAG_TO_ID,
        max_length=3,
    )

    assert "overlength" in result["issues"]


# ============================================================
# INVALID GOLD OFFSET
# ============================================================

def test_invalid_gold_offset_rejected():
    record = {
        "record_id": "example-001",
        "partition": "train",
        "text_source": "reference",
        "reference_text": "Open Chrome",
        "text": "Open Chrome",
        "text_label": {
            "intent": "OPEN_APP",
            "slots": [{
                "slot_type": "APP",
                "start": 0,
                "end": 6,
                "value": "Chrome",
            }],
        },
    }

    config = {
        "intents": ["OPEN_APP"],
        "entity_types": ["APP"],
    }

    with pytest.raises(
        ValueError,
        match="Slot value/offset mismatch",
    ):
        validate_record(
            record, config, "train"
        )


# ============================================================
# NEW: EXACT SLURP ID 17103 REGRESSION TEST
# ============================================================

def test_deberta_redundant_marker_raju_phone():
    text = "raju phone book"

    slots = [{
        "slot_type": "person",
        "start": 0,
        "end": 10,
        "value": "raju phone",
    }]

    offsets = [
        (0, 0),
        (0, 1),
        (0, 4),
        (4, 10),
        (10, 15),
        (0, 0),
    ]

    token_strings = [
        "[CLS]",
        "▁",
        "raju",
        "▁phone",
        "▁book",
        "[SEP]",
    ]

    result = align_gold_to_tokens(
        text=text,
        slots=slots,
        offsets=offsets,
        tag_to_id=TAG_TO_ID,
        token_strings=token_strings,
    )

    assert result["issues"] == []

    assert result["redundant_marker_tokens"] == 1

    assert result["label_ids"] == [
        -100,
        -100,
        TAG_TO_ID["B-person"],
        TAG_TO_ID["I-person"],
        TAG_TO_ID["O"],
        -100,
    ]


# ============================================================
# NEW: REAL OVERLAPPING TOKENS MUST STILL FAIL
# ============================================================

def test_real_overlapping_token_offsets_rejected():
    text = "Open Chrome"

    slots = [{
        "slot_type": "APP",
        "start": 5,
        "end": 11,
        "value": "Chrome",
    }]

    offsets = [
        (0, 0),
        (0, 4),
        (0, 4),
        (5, 11),
        (0, 0),
    ]

    token_strings = [
        "[CLS]",
        "Open",
        "Open",
        "Chrome",
        "[SEP]",
    ]

    result = align_gold_to_tokens(
        text=text,
        slots=slots,
        offsets=offsets,
        tag_to_id=TAG_TO_ID,
        token_strings=token_strings,
    )

    assert (
        "overlapping_token_offsets"
        in result["issues"]
    )

    assert result["redundant_marker_tokens"] == 0


# ============================================================
# NEW: UNVERIFIED MARKER CANNOT BE SILENTLY IGNORED
# ============================================================

def test_unverified_marker_is_rejected():
    text = "raju"

    slots = [{
        "slot_type": "person",
        "start": 0,
        "end": 4,
        "value": "raju",
    }]

    offsets = [
        (0, 0),
        (0, 1),
        (1, 4),
        (0, 0),
    ]

    token_strings = [
        "[CLS]",
        "▁",
        "aju",
        "[SEP]",
    ]

    result = align_gold_to_tokens(
        text=text,
        slots=slots,
        offsets=offsets,
        tag_to_id=TAG_TO_ID,
        token_strings=token_strings,
    )

    assert "unresolved_marker_token" in result["issues"]
    assert result["redundant_marker_tokens"] == 0
