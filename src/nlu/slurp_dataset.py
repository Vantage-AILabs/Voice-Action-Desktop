
import json
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset, DataLoader

from scripts.audit_slurp_bio_alignment import (
    align_gold_to_tokens,
    validate_record,
)


ROOT = Path(__file__).resolve().parents[2]

DEFAULT_DATA_DIR = ROOT / "data/processed/slurp"
DEFAULT_LABEL_PATH = ROOT / "configs/nlu/slurp_labels.json"

SPLITS = ("train", "devel", "test")
DEFAULT_MAX_LENGTH = 128


class SLURPJointDataset(Dataset):
    """
    SLURP Dataset for joint intent classification
    and BIO slot tagging.

    Uses the exact alignment implementation verified
    in Stage 14A.3.

    Does not truncate or modify gold annotations.
    """

    def __init__(
        self,
        split,
        tokenizer,
        data_dir=None,
        label_path=None,
        max_length=DEFAULT_MAX_LENGTH,
    ):
        if split not in SPLITS:
            raise ValueError(
                f"Unsupported SLURP split: {split}"
            )

        if not getattr(tokenizer, "is_fast", False):
            raise ValueError(
                "SLURP requires a Fast tokenizer."
            )

        if max_length < 2:
            raise ValueError("Invalid max_length.")

        self.split = split
        self.tokenizer = tokenizer
        self.max_length = max_length

        self.data_dir = Path(
            data_dir or DEFAULT_DATA_DIR
        )
        self.label_path = Path(
            label_path or DEFAULT_LABEL_PATH
        )

        self.config = json.loads(
            self.label_path.read_text(
                encoding="utf-8"
            )
        )

        intents = self.config["intents"]
        slot_tags = self.config["slot_tags"]

        if (
            len(intents) != len(set(intents))
            or len(slot_tags) != len(set(slot_tags))
        ):
            raise ValueError(
                "Duplicate labels in SLURP config."
            )

        if "O" not in slot_tags:
            raise ValueError(
                "Missing O label in BIO vocabulary."
            )

        self.intent_to_id = {
            name: index
            for index, name in enumerate(intents)
        }

        self.tag_to_id = {
            name: index
            for index, name in enumerate(slot_tags)
        }

        self.id_to_intent = {
            index: name
            for name, index in self.intent_to_id.items()
        }

        source_path = (
            self.data_dir / f"{split}.jsonl"
        )

        if not source_path.exists():
            raise FileNotFoundError(source_path)

        self.records = []
        self.validated_slots = []

        seen_ids = set()

        with source_path.open(
            encoding="utf-8"
        ) as file:
            for line_number, line in enumerate(
                file, start=1
            ):
                if not line.strip():
                    continue

                record = json.loads(line)

                record_id = record["record_id"]

                if record_id in seen_ids:
                    raise ValueError(
                        f"Duplicate record ID: {record_id}"
                    )

                seen_ids.add(record_id)

                try:
                    slots = validate_record(
                        record,
                        self.config,
                        split,
                    )
                except (ValueError, KeyError) as exc:
                    raise ValueError(
                        f"Invalid record {record_id} "
                        f"at line {line_number}"
                    ) from exc

                self.records.append(record)
                self.validated_slots.append(slots)

        if not self.records:
            raise ValueError(
                f"SLURP split is empty: {split}"
            )

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        slots = self.validated_slots[index]

        text = record["text"]

        # No truncation: reject problematic examples
        # rather than silently losing gold entities.
        encoding = self.tokenizer(
            text,
            add_special_tokens=True,
            return_offsets_mapping=True,
            truncation=False,
            padding=False,
        )

        offsets = encoding["offset_mapping"]
        token_strings = encoding.tokens()

        alignment = align_gold_to_tokens(
            text=text,
            slots=slots,
            offsets=offsets,
            tag_to_id=self.tag_to_id,
            max_length=self.max_length,
            token_strings=token_strings,
        )

        if alignment["issues"]:
            raise ValueError(
                f"BIO alignment failed for "
                f"{record['record_id']}: "
                f"{alignment['issues']}"
            )

        input_ids = list(encoding["input_ids"])
        attention_mask = list(
            encoding["attention_mask"]
        )
        slot_labels = alignment["label_ids"]

        if not (
            len(input_ids)
            == len(attention_mask)
            == len(slot_labels)
            == len(offsets)
        ):
            raise ValueError(
                "Tokenizer and label length mismatch."
            )

        intent_name = record["text_label"]["intent"]
        intent_id = self.intent_to_id[intent_name]

        item = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "intent_labels": intent_id,
            "slot_labels": slot_labels,

            # Metadata for evaluation and debugging.
            # These are not passed directly to the model.
            "record_id": record["record_id"],
            "text": text,
            "gold_slots": slots,
            "offset_mapping": [
                (int(start), int(end))
                for start, end in offsets
            ],
        }

        if "token_type_ids" in encoding:
            item["token_type_ids"] = list(
                encoding["token_type_ids"]
            )

        return item


class SLURPJointCollator:
    """
    Dynamically pad each batch.

    input_ids: padded with tokenizer.pad_token_id
    attention_mask: padded with 0
    slot_labels: padded with -100

    Padded positions never contribute to slot loss.
    """

    def __init__(self, tokenizer):
        pad_token_id = getattr(
            tokenizer, "pad_token_id", None
        )

        if pad_token_id is None:
            raise ValueError(
                "Tokenizer must have a pad_token_id."
            )

        self.pad_token_id = pad_token_id

    def __call__(self, features):
        if not features:
            raise ValueError("Cannot collate an empty batch.")

        def pad_field(name, padding_value):
            tensors = [
                torch.tensor(
                    item[name],
                    dtype=torch.long,
                )
                for item in features
            ]

            return pad_sequence(
                tensors,
                batch_first=True,
                padding_value=padding_value,
            )

        batch = {
            "input_ids": pad_field(
                "input_ids",
                self.pad_token_id,
            ),
            "attention_mask": pad_field(
                "attention_mask",
                0,
            ),
            "slot_labels": pad_field(
                "slot_labels",
                -100,
            ),
            "intent_labels": torch.tensor(
                [
                    item["intent_labels"]
                    for item in features
                ],
                dtype=torch.long,
            ),

            # Keep evaluation metadata outside model inputs.
            "record_ids": [
                item["record_id"]
                for item in features
            ],
            "texts": [
                item["text"]
                for item in features
            ],
            "gold_slots": [
                item["gold_slots"]
                for item in features
            ],
            "offset_mappings": [
                item["offset_mapping"]
                for item in features
            ],
        }

        if all(
            "token_type_ids" in item
            for item in features
        ):
            batch["token_type_ids"] = pad_field(
                "token_type_ids",
                0,
            )

        if not (
            batch["input_ids"].shape
            == batch["attention_mask"].shape
            == batch["slot_labels"].shape
        ):
            raise ValueError(
                "Batch tensor shapes disagree."
            )

        return batch


def make_slurp_dataloader(
    dataset,
    batch_size=8,
    shuffle=False,
    num_workers=0,
):
    if batch_size < 1:
        raise ValueError("Invalid batch size.")

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=SLURPJointCollator(
            dataset.tokenizer
        ),
    )
