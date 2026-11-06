
import json
from collections import Counter

import torch
from transformers import AutoTokenizer

from scripts.check_desktop_dataset_plan import (
    ROOT,
    PLAN_PATH,
    read_json,
)

from src.nlu.desktop_dataset import (
    DesktopJointDataset,
    make_desktop_dataloader,
    SAFE_INTENTS,
)


# ============================================================
# CONFIGURATION
# ============================================================

MODELS = {
    "distilbert": "distilbert/distilbert-base-uncased",
    "deberta": "microsoft/deberta-v3-base",
}

AUDIT_PARTITIONS = (
    "fit",
    "model_select",
    "verifier_reserve",
    "temperature_calibration",
    "policy_tuning",
)

BATCH_SIZE = 32
MAX_LENGTH = 128

REPORT_PATH = (
    ROOT / "data/reports/desktop_dataloader_smoke_report.json"
)


# ============================================================
# BATCH VALIDATION
# ============================================================

def validate_batch(batch, dataset):
    input_ids = batch["input_ids"]
    attention_mask = batch["attention_mask"]
    slot_labels = batch["slot_labels"]
    intent_labels = batch["intent_labels"]

    if input_ids.ndim != 2:
        raise ValueError("Invalid input_ids dimensions.")

    if (
        attention_mask.shape != input_ids.shape
        or slot_labels.shape != input_ids.shape
    ):
        raise ValueError("Batch tensor shapes disagree.")

    batch_size, sequence_length = input_ids.shape

    if intent_labels.shape != (batch_size,):
        raise ValueError("Invalid intent label shape.")

    if sequence_length > MAX_LENGTH:
        raise ValueError("Sequence exceeds MAX_LENGTH.")

    if len(batch["record_ids"]) != batch_size:
        raise ValueError("Record metadata length mismatch.")

    if len(batch["family_ids"]) != batch_size:
        raise ValueError("Family metadata length mismatch.")

    if len(batch["partitions"]) != batch_size:
        raise ValueError("Partition metadata length mismatch.")

    if any(
        partition != dataset.partition
        for partition in batch["partitions"]
    ):
        raise ValueError("Mixed dataset partitions.")

    number_of_intents = len(
        dataset.intent_to_id
    )

    number_of_tags = len(
        dataset.tag_to_id
    )

    valid_intents = (
        (intent_labels >= 0)
        & (intent_labels < number_of_intents)
    )

    if not torch.all(valid_intents).item():
        raise ValueError("Invalid intent label ID.")

    valid_slot_labels = (
        (slot_labels == -100)
        | (
            (slot_labels >= 0)
            & (slot_labels < number_of_tags)
        )
    )

    if not torch.all(valid_slot_labels).item():
        raise ValueError("Invalid BIO label ID.")

    padding_mask = attention_mask == 0

    if not torch.all(
        slot_labels[padding_mask] == -100
    ).item():
        raise ValueError(
            "Padding has an active slot label."
        )

    o_id = dataset.tag_to_id["O"]

    intent_counts = Counter()

    for row_index, intent_id in enumerate(
        intent_labels.tolist()
    ):
        intent_name = dataset.id_to_intent[
            intent_id
        ]

        intent_counts[intent_name] += 1

        row_labels = slot_labels[row_index]

        active_labels = row_labels[
            row_labels != -100
        ]

        if intent_name in SAFE_INTENTS:
            if not torch.all(
                active_labels == o_id
            ).item():
                raise ValueError(
                    f"{intent_name} has executable BIO tags."
                )

        else:
            has_entity = torch.any(
                (active_labels != o_id)
            ).item()

            if not has_entity:
                raise ValueError(
                    "Executable command has no BIO entity."
                )

    return {
        "records": batch_size,
        "max_length": sequence_length,
        "intent_counts": intent_counts,
    }


# ============================================================
# AUDIT ONE MODEL
# ============================================================

def inspect_model(model_name, model_id, plan):
    print("\n" + "=" * 60)
    print("MODEL:", model_name)
    print("TOKENIZER:", model_id)
    print("=" * 60)

    tokenizer = AutoTokenizer.from_pretrained(
        model_id,
        use_fast=True,
    )

    if not tokenizer.is_fast:
        raise ValueError("Fast tokenizer required.")

    model_report = {
        "tokenizer": model_id,
        "partitions": {},
    }

    for partition in AUDIT_PARTITIONS:
        dataset = DesktopJointDataset(
            partition=partition,
            tokenizer=tokenizer,
            max_length=MAX_LENGTH,
        )

        expected_records = plan["partitions"][
            partition
        ]

        if len(dataset) != expected_records:
            raise ValueError(
                f"{partition}: incorrect dataset count."
            )

        loader = make_desktop_dataloader(
            dataset,
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=0,
        )

        checked_records = 0
        checked_batches = 0
        longest_sequence = 0
        intent_counts = Counter()
        first_batch_shape = None

        # Full pass through the partition.
        for batch in loader:
            result = validate_batch(
                batch,
                dataset,
            )

            if first_batch_shape is None:
                first_batch_shape = tuple(
                    batch["input_ids"].shape
                )

            checked_records += result["records"]
            checked_batches += 1

            longest_sequence = max(
                longest_sequence,
                result["max_length"],
            )

            intent_counts.update(
                result["intent_counts"]
            )

        if checked_records != expected_records:
            raise ValueError(
                f"{partition}: incomplete DataLoader pass."
            )

        if set(intent_counts) != set(
            dataset.intent_to_id
        ):
            raise ValueError(
                f"{partition}: incomplete intent coverage."
            )

        model_report["partitions"][partition] = {
            "records": checked_records,
            "batches": checked_batches,
            "maximum_batch_sequence_length": (
                longest_sequence
            ),
            "intent_counts": dict(
                sorted(intent_counts.items())
            ),
        }

        print(f"\nSPLIT: {partition}")
        print("Records checked:", checked_records)
        print("Batches checked:", checked_batches)
        print("First batch shape:", first_batch_shape)
        print("Longest sequence:", longest_sequence)
        print("Status: PASSED")

    return model_report


# ============================================================
# MAIN
# ============================================================

def main():
    plan = read_json(PLAN_PATH)

    if "final_test" in AUDIT_PARTITIONS:
        raise RuntimeError(
            "final_test must remain held out."
        )

    report = {
        "schema_version": "0.1",
        "task": "desktop_dataloader_smoke",
        "batch_size": BATCH_SIZE,
        "max_length": MAX_LENGTH,
        "training_performed": False,
        "final_test_accessed": False,
        "models": {},
    }

    for model_name, model_id in MODELS.items():
        result = inspect_model(
            model_name,
            model_id,
            plan,
        )

        report["models"][model_name] = result

        print(
            f"\n{model_name.upper()} "
            "DATALOADER: PASSED"
        )

    REPORT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    REPORT_PATH.write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n" + "=" * 60)
    print("DESKTOP DATALOADER AUDIT SUMMARY")
    print("=" * 60)

    print("Models checked:", len(MODELS))
    print("Partitions per model:", len(AUDIT_PARTITIONS))

    print(
        "Records per model:",
        sum(
            plan["partitions"][partition]
            for partition in AUDIT_PARTITIONS
        ),
    )

    print("Final test accessed: NO")
    print("Model training performed: NO")
    print("Report:", REPORT_PATH)

    print("\nDESKTOP DATALOADER SMOKE: PASSED")


if __name__ == "__main__":
    main()
