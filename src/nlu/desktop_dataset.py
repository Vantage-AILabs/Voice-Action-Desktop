
import json
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader

from scripts.audit_slurp_bio_alignment import (
    align_gold_to_tokens,
)

from scripts.check_desktop_dataset_plan import (
    ROOT,
    PLAN_PATH,
    read_json,
    validate_plan,
)

from src.nlu.slurp_dataset import SLURPJointCollator


# ============================================================
# CONFIGURATION
# ============================================================

DEFAULT_DATA_DIR = ROOT / "data/processed/desktop"

DEFAULT_LABEL_PATH = (
    ROOT / "configs/nlu/desktop_labels.json"
)

DEFAULT_MAX_LENGTH = 128

SAFE_INTENTS = {"NO_ACTION", "OOS"}

REQUIRED_SLOTS = {
    "OPEN_APP": {"APP"},
    "FIND_FILE": {"QUERY"},
    "CREATE_FOLDER": {"NEW_NAME"},
    "COPY_FILE": {"SOURCE", "DESTINATION"},
    "MOVE_FILE": {"SOURCE", "DESTINATION"},
    "RENAME_FILE": {"SOURCE", "NEW_NAME"},
}


# ============================================================
# RECORD VALIDATION
# ============================================================

def validate_desktop_record(record, config, partition):
    """
    Validate one saved synthetic Desktop record.

    Return sorted gold slot spans.

    Important:
    Character offsets are zero-based and end-exclusive.
    """

    if record.get("schema_version") != "0.1":
        raise ValueError("Invalid schema version.")

    if record.get("dataset") != "desktop_voice_to_action":
        raise ValueError("Incorrect dataset name.")

    if record.get("partition") != partition:
        raise ValueError("Partition mismatch.")

    if record.get("text_source") != "reference":
        raise ValueError("Unexpected text source.")

    if record.get("label_status") != "synthetic_gold":
        raise ValueError("Unexpected label status.")

    text = record.get("text")

    if not isinstance(text, str) or not text.strip():
        raise ValueError("Empty or invalid text.")

    if record.get("reference_text") != text:
        raise ValueError("Reference text mismatch.")

    family_id = record.get("family_id")

    if not isinstance(family_id, str) or not family_id:
        raise ValueError("Invalid family ID.")

    label = record["text_label"]
    intent = label["intent"]

    if intent not in config["intents"]:
        raise ValueError("Unknown Desktop intent.")

    if label.get("missing_fields") != []:
        raise ValueError("Unexpected missing fields.")

    slots = label["slots"]

    if not isinstance(slots, list):
        raise ValueError("Invalid slots list.")

    allowed_slot_types = set(
        config["entity_types"]
    ) if "entity_types" in config else {
        tag[2:]
        for tag in config["slot_tags"]
        if tag.startswith("B-")
    }

    ordered = sorted(
        slots,
        key=lambda item: (
            item["start"],
            item["end"],
        ),
    )

    previous_end = 0

    for slot in ordered:
        slot_type = slot["slot_type"]
        start = slot["start"]
        end = slot["end"]

        if slot_type not in allowed_slot_types:
            raise ValueError("Unknown Desktop slot type.")

        if type(start) is not int or type(end) is not int:
            raise ValueError("Non-integer slot offsets.")

        if not 0 <= start < end <= len(text):
            raise ValueError("Invalid slot offsets.")

        if start < previous_end:
            raise ValueError("Overlapping gold slots.")

        if text[start:end] != slot["value"]:
            raise ValueError("Slot value/offset mismatch.")

        previous_end = end

    actual_types = {
        slot["slot_type"]
        for slot in ordered
    }

    if intent in SAFE_INTENTS:
        if ordered:
            raise ValueError(
                "NO_ACTION/OOS cannot have executable slots."
            )

    else:
        required = REQUIRED_SLOTS[intent]

        if not required.issubset(actual_types):
            raise ValueError(
                "Missing required Desktop slot."
            )

    original_goal = record["original_goal"]

    if original_goal["intent"] != intent:
        raise ValueError("Original goal intent mismatch.")

    expected_goal_slots = [
        {
            "slot_type": slot["slot_type"],
            "value": slot["value"],
        }
        for slot in ordered
    ]

    if (
        original_goal["slot_values"]
        != expected_goal_slots
    ):
        raise ValueError("Original goal values mismatch.")

    return ordered


# ============================================================
# PYTORCH DATASET
# ============================================================

class DesktopJointDataset(Dataset):
    """
    Desktop dataset for joint intent + slot training.

    Reads one of the six prepared partitions.

    Uses the same verified BIO alignment implementation
    as the SLURP DataLoader.

    This class never performs desktop actions.
    """

    def __init__(
        self,
        partition,
        tokenizer,
        data_dir=None,
        label_path=None,
        max_length=DEFAULT_MAX_LENGTH,
    ):
        plan = read_json(PLAN_PATH)

        if partition not in plan["partitions"]:
            raise ValueError(
                f"Unknown Desktop partition: {partition}"
            )

        if not getattr(tokenizer, "is_fast", False):
            raise ValueError(
                "Desktop Dataset requires a Fast tokenizer."
            )

        if (
            type(max_length) is not int
            or max_length < 2
        ):
            raise ValueError("Invalid max_length.")

        self.partition = partition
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

        # Require exactly the existing 8 intents
        # and 11 Desktop BIO tags.
        validate_plan(plan, self.config)

        self.intent_to_id = {
            name: index
            for index, name in enumerate(
                self.config["intents"]
            )
        }

        self.id_to_intent = {
            index: name
            for name, index in self.intent_to_id.items()
        }

        self.tag_to_id = {
            name: index
            for index, name in enumerate(
                self.config["slot_tags"]
            )
        }

        self.id_to_tag = {
            index: name
            for name, index in self.tag_to_id.items()
        }

        source_path = (
            self.data_dir / f"{partition}.jsonl"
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

                try:
                    record = json.loads(line)

                    record_id = record["record_id"]

                    if (
                        not isinstance(record_id, str)
                        or not record_id
                    ):
                        raise ValueError(
                            "Invalid record ID."
                        )

                    if record_id in seen_ids:
                        raise ValueError(
                            f"Duplicate record ID: {record_id}"
                        )

                    seen_ids.add(record_id)

                    slots = validate_desktop_record(
                        record,
                        self.config,
                        partition,
                    )

                except (
                    ValueError,
                    KeyError,
                    TypeError,
                    json.JSONDecodeError,
                ) as exc:
                    raise ValueError(
                        f"{partition}/line-{line_number}: {exc}"
                    ) from exc

                self.records.append(record)
                self.validated_slots.append(slots)

        if not self.records:
            raise ValueError(
                f"Desktop partition is empty: {partition}"
            )

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        slots = self.validated_slots[index]
        text = record["text"]

        encoding = self.tokenizer(
            text,
            add_special_tokens=True,
            return_offsets_mapping=True,
            truncation=False,
            padding=False,
        )

        offsets = encoding["offset_mapping"]

        # Critical for the verified DeBERTa workaround.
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

        input_ids = list(
            encoding["input_ids"]
        )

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
                "Input and label lengths disagree."
            )

        intent_name = record["text_label"]["intent"]

        result = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "intent_labels": (
                self.intent_to_id[intent_name]
            ),
            "slot_labels": slot_labels,

            # Metadata, excluded from model forward.
            "record_id": record["record_id"],
            "family_id": record["family_id"],
            "partition": self.partition,
            "text": text,
            "gold_slots": slots,
            "offset_mapping": [
                (int(start), int(end))
                for start, end in offsets
            ],
        }

        if "token_type_ids" in encoding:
            result["token_type_ids"] = list(
                encoding["token_type_ids"]
            )

        return result


# ============================================================
# COLLATOR
# ============================================================

class DesktopJointCollator(SLURPJointCollator):
    """
    Reuse the same verified dynamic padding as SLURP.

    Adds Desktop family/partition metadata.

    Special/padding slot labels remain -100.
    """

    def __call__(self, features):
        batch = super().__call__(features)

        batch["family_ids"] = [
            item["family_id"]
            for item in features
        ]

        batch["partitions"] = [
            item["partition"]
            for item in features
        ]

        return batch


# ============================================================
# DATALOADER FACTORY
# ============================================================

def make_desktop_dataloader(
    dataset,
    batch_size=8,
    shuffle=False,
    num_workers=0,
    seed=2026,
):
    if not isinstance(dataset, DesktopJointDataset):
        raise TypeError(
            "Expected a DesktopJointDataset."
        )

    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("Invalid batch size.")

    if type(num_workers) is not int or num_workers < 0:
        raise ValueError("Invalid num_workers.")

    if shuffle and dataset.partition != "fit":
        raise ValueError(
            "Only fit partition may be shuffled."
        )

    generator = torch.Generator()
    generator.manual_seed(seed)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=DesktopJointCollator(
            dataset.tokenizer
        ),
        generator=generator,
        drop_last=False,
    )
