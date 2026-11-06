
import json
import re
from copy import deepcopy

import pytest

from scripts.check_desktop_dataset_plan import (
    ROOT,
)

from src.nlu.desktop_dataset import (
    DesktopJointDataset,
    DesktopJointCollator,
    make_desktop_dataloader,
)


# ============================================================
# FAKE FAST TOKENIZER
# ============================================================

class FakeEncoding(dict):
    def __init__(self, data, token_strings):
        super().__init__(data)
        self._token_strings = token_strings

    def tokens(self):
        return self._token_strings


class FakeFastTokenizer:
    is_fast = True
    pad_token_id = 0

    def __call__(self, text, **kwargs):
        assert kwargs["return_offsets_mapping"] is True
        assert kwargs["truncation"] is False
        assert kwargs["padding"] is False

        # Simulate the verified DeBERTa marker case.
        if text == "open Chrome":
            offsets = [
                (0, 0),
                (0, 4),
                (5, 6),
                (4, 11),
                (0, 0),
            ]

            token_strings = [
                "[CLS]",
                "open",
                "▁",
                "▁Chrome",
                "[SEP]",
            ]

        else:
            word_matches = list(
                re.finditer(r"\S+", text)
            )

            offsets = (
                [(0, 0)]
                + [
                    match.span()
                    for match in word_matches
                ]
                + [(0, 0)]
            )

            token_strings = (
                ["[CLS]"]
                + [
                    match.group(0)
                    for match in word_matches
                ]
                + ["[SEP]"]
            )

        length = len(offsets)

        return FakeEncoding(
            {
                "input_ids": (
                    [101]
                    + list(range(1000, 1000 + length - 2))
                    + [102]
                ),
                "attention_mask": [1] * length,
                "offset_mapping": offsets,
            },
            token_strings,
        )


class FakeSlowTokenizer(FakeFastTokenizer):
    is_fast = False


# ============================================================
# TEST RECORD HELPERS
# ============================================================

def make_record(
    record_id,
    text,
    intent,
    slots,
    partition="fit",
):
    return {
        "schema_version": "0.1",
        "dataset": "desktop_voice_to_action",
        "record_id": record_id,
        "family_id": "test-family-001",
        "partition": partition,
        "text_source": "reference",
        "reference_text": text,
        "text": text,
        "label_status": "synthetic_gold",
        "original_goal": {
            "intent": intent,
            "slot_values": [
                {
                    "slot_type": slot["slot_type"],
                    "value": slot["value"],
                }
                for slot in slots
            ],
        },
        "text_label": {
            "intent": intent,
            "slots": slots,
            "missing_fields": [],
        },
    }


@pytest.fixture
def dataset_paths(tmp_path):
    data_dir = tmp_path / "desktop"
    data_dir.mkdir()

    label_path = (
        ROOT / "configs/nlu/desktop_labels.json"
    )

    records = [
        make_record(
            record_id="test-copy-001",
            text="copy notes.txt to Archive",
            intent="COPY_FILE",
            slots=[
                {
                    "slot_type": "SOURCE",
                    "start": 5,
                    "end": 14,
                    "value": "notes.txt",
                },
                {
                    "slot_type": "DESTINATION",
                    "start": 18,
                    "end": 25,
                    "value": "Archive",
                },
            ],
        ),

        make_record(
            record_id="test-open-001",
            text="open Chrome",
            intent="OPEN_APP",
            slots=[
                {
                    "slot_type": "APP",
                    "start": 5,
                    "end": 11,
                    "value": "Chrome",
                },
            ],
        ),

        make_record(
            record_id="test-negative-001",
            text="do not move notes.txt to Archive",
            intent="NO_ACTION",
            slots=[],
        ),

        make_record(
            record_id="test-oos-001",
            text="tell me the weather in London",
            intent="OOS",
            slots=[],
        ),
    ]

    path = data_dir / "fit.jsonl"

    with path.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(
                json.dumps(record) + "\n"
            )

    return {
        "data_dir": data_dir,
        "label_path": label_path,
        "records": records,
    }


def create_dataset(
    paths,
    partition="fit",
    tokenizer=None,
    max_length=128,
):
    return DesktopJointDataset(
        partition=partition,
        tokenizer=tokenizer or FakeFastTokenizer(),
        data_dir=paths["data_dir"],
        label_path=paths["label_path"],
        max_length=max_length,
    )


# ============================================================
# 1. BASIC DATASET LOADING
# ============================================================

def test_dataset_length_and_labels(dataset_paths):
    dataset = create_dataset(dataset_paths)

    assert len(dataset) == 4

    assert len(dataset.intent_to_id) == 8
    assert len(dataset.tag_to_id) == 11

    assert "NO_ACTION" in dataset.intent_to_id
    assert "OOS" in dataset.intent_to_id


# ============================================================
# 2. COPY FILE SLOT LABELS
# ============================================================

def test_copy_file_token_labels(dataset_paths):
    dataset = create_dataset(dataset_paths)
    item = dataset[0]

    tag_to_id = dataset.tag_to_id

    assert item["intent_labels"] == (
        dataset.intent_to_id["COPY_FILE"]
    )

    assert item["slot_labels"] == [
        -100,
        tag_to_id["O"],
        tag_to_id["B-SOURCE"],
        tag_to_id["O"],
        tag_to_id["B-DESTINATION"],
        -100,
    ]

    assert item["family_id"] == "test-family-001"


# ============================================================
# 3. DEBERTA REDUNDANT MARKER
# ============================================================

def test_deberta_marker_is_masked(dataset_paths):
    dataset = create_dataset(dataset_paths)
    item = dataset[1]

    assert item["slot_labels"] == [
        -100,
        dataset.tag_to_id["O"],
        -100,
        dataset.tag_to_id["B-APP"],
        -100,
    ]


# ============================================================
# 4. NO_ACTION AND OOS
# ============================================================

def test_no_action_and_oos_have_o_tags(dataset_paths):
    dataset = create_dataset(dataset_paths)

    for index in (2, 3):
        item = dataset[index]

        active_labels = [
            value
            for value in item["slot_labels"]
            if value != -100
        ]

        assert active_labels
        assert all(
            value == dataset.tag_to_id["O"]
            for value in active_labels
        )


# ============================================================
# 5. DYNAMIC PADDING
# ============================================================

def test_dynamic_padding(dataset_paths):
    dataset = create_dataset(dataset_paths)

    collator = DesktopJointCollator(
        dataset.tokenizer
    )

    batch = collator([
        dataset[0],
        dataset[1],
    ])

    assert tuple(
        batch["input_ids"].shape
    ) == (2, 6)

    assert tuple(
        batch["slot_labels"].shape
    ) == (2, 6)

    assert batch["attention_mask"][1].tolist() == [
        1, 1, 1, 1, 1, 0
    ]

    assert batch["slot_labels"][1][-1].item() == -100

    assert batch["family_ids"] == [
        "test-family-001",
        "test-family-001",
    ]


# ============================================================
# 6. DATALOADER BATCH
# ============================================================

def test_dataloader_batch(dataset_paths):
    dataset = create_dataset(dataset_paths)

    loader = make_desktop_dataloader(
        dataset,
        batch_size=2,
        shuffle=False,
        num_workers=0,
    )

    batch = next(iter(loader))

    assert batch["record_ids"] == [
        "test-copy-001",
        "test-open-001",
    ]

    assert batch["intent_labels"].tolist() == [
        dataset.intent_to_id["COPY_FILE"],
        dataset.intent_to_id["OPEN_APP"],
    ]


# ============================================================
# 7. OVERLENGTH REJECTION
# ============================================================

def test_overlength_rejected(dataset_paths):
    dataset = create_dataset(
        dataset_paths,
        max_length=3,
    )

    with pytest.raises(
        ValueError,
        match="overlength",
    ):
        _ = dataset[0]


# ============================================================
# 8. INVALID GOLD OFFSET
# ============================================================

def test_bad_offset_rejected(dataset_paths):
    path = (
        dataset_paths["data_dir"] / "fit.jsonl"
    )

    records = deepcopy(
        dataset_paths["records"]
    )

    records[0]["text_label"]["slots"][0]["start"] = 6

    with path.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(
                json.dumps(record) + "\n"
            )

    with pytest.raises(
        ValueError,
        match="Slot value/offset mismatch",
    ):
        create_dataset(dataset_paths)


# ============================================================
# 9. DUPLICATE RECORD ID
# ============================================================

def test_duplicate_record_id_rejected(dataset_paths):
    path = (
        dataset_paths["data_dir"] / "fit.jsonl"
    )

    duplicate = dataset_paths["records"][0]

    with path.open("a", encoding="utf-8") as file:
        file.write(
            json.dumps(duplicate) + "\n"
        )

    with pytest.raises(
        ValueError,
        match="Duplicate record ID",
    ):
        create_dataset(dataset_paths)


# ============================================================
# 10. WRONG PARTITION
# ============================================================

def test_partition_mismatch_rejected(dataset_paths):
    record = deepcopy(
        dataset_paths["records"][0]
    )

    record["partition"] = "fit"

    path = (
        dataset_paths["data_dir"]
        / "model_select.jsonl"
    )

    path.write_text(
        json.dumps(record) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError,
        match="Partition mismatch",
    ):
        create_dataset(
            dataset_paths,
            partition="model_select",
        )


# ============================================================
# 11. SLOW TOKENIZER REJECTION
# ============================================================

def test_slow_tokenizer_rejected(dataset_paths):
    with pytest.raises(
        ValueError,
        match="Fast tokenizer",
    ):
        create_dataset(
            dataset_paths,
            tokenizer=FakeSlowTokenizer(),
        )


# ============================================================
# 12. SHUFFLING RESERVED SPLITS IS FORBIDDEN
# ============================================================

def test_shuffle_only_fit(dataset_paths):
    record = deepcopy(
        dataset_paths["records"][0]
    )

    record["partition"] = "model_select"

    path = (
        dataset_paths["data_dir"]
        / "model_select.jsonl"
    )

    path.write_text(
        json.dumps(record) + "\n",
        encoding="utf-8",
    )

    dataset = create_dataset(
        dataset_paths,
        partition="model_select",
    )

    with pytest.raises(
        ValueError,
        match="Only fit partition",
    ):
        make_desktop_dataloader(
            dataset,
            batch_size=1,
            shuffle=True,
        )


# ============================================================
# 13. MISSING REQUIRED EXECUTABLE SLOT
# ============================================================

def test_missing_required_slot_rejected(dataset_paths):
    records = deepcopy(
        dataset_paths["records"]
    )

    # COPY_FILE requires SOURCE and DESTINATION.
    records[0]["text_label"]["slots"] = [
        records[0]["text_label"]["slots"][0]
    ]

    path = (
        dataset_paths["data_dir"] / "fit.jsonl"
    )

    with path.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(
                json.dumps(record) + "\n"
            )

    with pytest.raises(
        ValueError,
        match="Missing required Desktop slot",
    ):
        create_dataset(dataset_paths)
