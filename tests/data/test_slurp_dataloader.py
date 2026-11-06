
import json

import pytest

from src.nlu.slurp_dataset import (
    SLURPJointDataset,
    SLURPJointCollator,
    make_slurp_dataloader,
)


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
        assert kwargs["truncation"] is False
        assert kwargs["return_offsets_mapping"] is True

        if text == "Open Chrome":
            return FakeEncoding(
                {
                    "input_ids": [101, 11, 12, 102],
                    "attention_mask": [1, 1, 1, 1],
                    "offset_mapping": [
                        (0, 0),
                        (0, 4),
                        (4, 11),
                        (0, 0),
                    ],
                },
                ["[CLS]", "Open", "▁Chrome", "[SEP]"],
            )

        if text == "raju phone book":
            return FakeEncoding(
                {
                    "input_ids": [
                        101, 20, 21, 22, 23, 102
                    ],
                    "attention_mask": [1] * 6,
                    "offset_mapping": [
                        (0, 0),
                        (0, 1),
                        (0, 4),
                        (4, 10),
                        (10, 15),
                        (0, 0),
                    ],
                },
                [
                    "[CLS]",
                    "▁",
                    "raju",
                    "▁phone",
                    "▁book",
                    "[SEP]",
                ],
            )

        raise ValueError(f"Unexpected text: {text}")


def make_record(record_id, text, intent, slot):
    return {
        "record_id": record_id,
        "partition": "train",
        "text_source": "reference",
        "reference_text": text,
        "text": text,
        "text_label": {
            "intent": intent,
            "slots": [slot],
            "missing_fields": [],
        },
    }


@pytest.fixture
def fixture_paths(tmp_path):
    data_dir = tmp_path / "slurp"
    data_dir.mkdir()

    label_path = tmp_path / "labels.json"

    labels = {
        "intents": [
            "OPEN_APP",
            "LOOKUP_PERSON",
        ],
        "entity_types": [
            "APP",
            "person",
        ],
        "slot_tags": [
            "O",
            "B-APP",
            "I-APP",
            "B-person",
            "I-person",
        ],
    }

    label_path.write_text(
        json.dumps(labels),
        encoding="utf-8",
    )

    records = [
        make_record(
            "example-1",
            "Open Chrome",
            "OPEN_APP",
            {
                "slot_type": "APP",
                "start": 5,
                "end": 11,
                "value": "Chrome",
            },
        ),
        make_record(
            "example-2",
            "raju phone book",
            "LOOKUP_PERSON",
            {
                "slot_type": "person",
                "start": 0,
                "end": 10,
                "value": "raju phone",
            },
        ),
    ]

    source_path = data_dir / "train.jsonl"

    with source_path.open(
        "w", encoding="utf-8"
    ) as file:
        for record in records:
            file.write(json.dumps(record) + "\n")

    return data_dir, label_path


def create_dataset(paths, max_length=128):
    data_dir, label_path = paths

    return SLURPJointDataset(
        split="train",
        tokenizer=FakeFastTokenizer(),
        data_dir=data_dir,
        label_path=label_path,
        max_length=max_length,
    )


def test_dataset_length(fixture_paths):
    dataset = create_dataset(fixture_paths)
    assert len(dataset) == 2


def test_intent_and_slot_labels(fixture_paths):
    dataset = create_dataset(fixture_paths)
    item = dataset[0]

    assert item["intent_labels"] == 0
    assert item["slot_labels"] == [
        -100, 0, 1, -100
    ]
    assert item["record_id"] == "example-1"


def test_deberta_marker_is_masked(fixture_paths):
    dataset = create_dataset(fixture_paths)
    item = dataset[1]

    assert item["intent_labels"] == 1
    assert item["slot_labels"] == [
        -100, -100, 3, 4, 0, -100
    ]


def test_dynamic_padding(fixture_paths):
    dataset = create_dataset(fixture_paths)

    collator = SLURPJointCollator(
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

    assert batch["attention_mask"][0].tolist() == [
        1, 1, 1, 1, 0, 0
    ]

    assert batch["slot_labels"][0].tolist() == [
        -100, 0, 1, -100, -100, -100
    ]


def test_dataloader_batch(fixture_paths):
    dataset = create_dataset(fixture_paths)

    loader = make_slurp_dataloader(
        dataset,
        batch_size=2,
        shuffle=False,
    )

    batch = next(iter(loader))

    assert batch["intent_labels"].tolist() == [
        0, 1
    ]
    assert batch["record_ids"] == [
        "example-1",
        "example-2",
    ]


def test_overlength_is_rejected(fixture_paths):
    dataset = create_dataset(
        fixture_paths,
        max_length=3,
    )

    with pytest.raises(
        ValueError,
        match="overlength",
    ):
        _ = dataset[0]


def test_invalid_gold_is_rejected(fixture_paths):
    data_dir, label_path = fixture_paths
    source_path = data_dir / "train.jsonl"

    records = [
        json.loads(line)
        for line in source_path.read_text(
            encoding="utf-8"
        ).splitlines()
    ]

    records[0]["text_label"]["slots"][0]["start"] = 4

    source_path.write_text(
        "\n".join(
            json.dumps(record)
            for record in records
        ) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError,
        match="Invalid record",
    ):
        SLURPJointDataset(
            split="train",
            tokenizer=FakeFastTokenizer(),
            data_dir=data_dir,
            label_path=label_path,
        )


def test_duplicate_ids_are_rejected(fixture_paths):
    data_dir, label_path = fixture_paths
    source_path = data_dir / "train.jsonl"

    first_line = source_path.read_text(
        encoding="utf-8"
    ).splitlines()[0]

    with source_path.open(
        "a", encoding="utf-8"
    ) as file:
        file.write(first_line + "\n")

    with pytest.raises(
        ValueError,
        match="Duplicate record ID",
    ):
        SLURPJointDataset(
            split="train",
            tokenizer=FakeFastTokenizer(),
            data_dir=data_dir,
            label_path=label_path,
        )
