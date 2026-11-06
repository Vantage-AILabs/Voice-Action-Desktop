
import json
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

PLAN_PATH = (
    ROOT / "configs/nlu/desktop_dataset_plan.json"
)

EXPECTED_INTENTS = {
    "OPEN_APP",
    "FIND_FILE",
    "CREATE_FOLDER",
    "COPY_FILE",
    "MOVE_FILE",
    "RENAME_FILE",
    "NO_ACTION",
    "OOS",
}

EXPECTED_SLOT_TYPES = {
    "APP",
    "SOURCE",
    "DESTINATION",
    "NEW_NAME",
    "QUERY",
}

EXPECTED_PARTITIONS = {
    "fit": 6000,
    "verifier_reserve": 2000,
    "model_select": 1000,
    "temperature_calibration": 500,
    "policy_tuning": 500,
    "final_test": 2000,
}


def read_json(path):
    return json.loads(
        Path(path).read_text(encoding="utf-8")
    )


def validate_plan(plan, labels):
    """
    Validate the Desktop dataset specification
    against the existing Desktop NLU label config.
    """

    if plan.get("schema_version") != "0.1":
        raise ValueError("Unsupported plan schema.")

    if plan.get("dataset") != "desktop_voice_to_action":
        raise ValueError("Unexpected dataset name.")

    if plan.get("target_records") != 12000:
        raise ValueError("Expected 12000 records.")

    if plan.get("split_unit") != "template_family":
        raise ValueError(
            "Splitting must be based on template families."
        )

    if plan.get("partitions") != EXPECTED_PARTITIONS:
        raise ValueError("Partition targets disagree.")

    if sum(plan["partitions"].values()) != 12000:
        raise ValueError("Partition total is incorrect.")

    if set(plan.get("required_intents", [])) != EXPECTED_INTENTS:
        raise ValueError("Incorrect planned intents.")

    if (
        len(plan["required_intents"])
        != len(EXPECTED_INTENTS)
    ):
        raise ValueError("Duplicate planned intent.")

    if (
        set(plan.get("required_slot_types", []))
        != EXPECTED_SLOT_TYPES
    ):
        raise ValueError("Incorrect planned slot types.")

    if (
        len(plan["required_slot_types"])
        != len(EXPECTED_SLOT_TYPES)
    ):
        raise ValueError("Duplicate planned slot type.")

    actual_intents = labels.get("intents", [])
    actual_tags = labels.get("slot_tags", [])

    if (
        len(actual_intents) != 8
        or set(actual_intents) != EXPECTED_INTENTS
    ):
        raise ValueError(
            "Desktop labels must contain exactly 8 intents."
        )

    expected_tags = {"O"}

    for slot_type in EXPECTED_SLOT_TYPES:
        expected_tags.add(f"B-{slot_type}")
        expected_tags.add(f"I-{slot_type}")

    if (
        len(actual_tags) != 11
        or set(actual_tags) != expected_tags
    ):
        raise ValueError(
            "Desktop BIO labels must contain exactly 11 tags."
        )

    annotation_rules = plan.get("annotation_rules", {})
    leakage_rules = plan.get("leakage_rules", {})

    if (
        annotation_rules.get("character_offsets")
        != "start_inclusive_end_exclusive"
    ):
        raise ValueError("Incorrect offset convention.")

    for key in (
        "no_action_for_negated_commands",
        "oos_for_unsupported_requests",
        "registry_entity_ids_are_not_gold_slots",
        "original_goal_separate_from_observed_text_label",
    ):
        if annotation_rules.get(key) is not True:
            raise ValueError(
                f"Missing annotation rule: {key}"
            )

    for key in (
        "family_must_belong_to_one_partition",
        "no_identical_text_across_partitions",
        "final_test_must_remain_held_out",
        "verifier_reserve_excluded_from_nlu_training",
        "temperature_and_policy_splits_separate",
    ):
        if leakage_rules.get(key) is not True:
            raise ValueError(
                f"Missing leakage rule: {key}"
            )

    return {
        "target_records": plan["target_records"],
        "intent_count": len(actual_intents),
        "slot_tag_count": len(actual_tags),
        "partition_count": len(plan["partitions"]),
    }


def validate_future_assignments(records, plan):
    """
    Validate a completed synthetic dataset.

    This function is for Stage 14B.2 / 14B.3.
    It does not generate dataset records.
    """

    family_partition = {}
    text_partition = {}
    record_ids = set()
    counts = Counter()

    for record in records:
        record_id = record["record_id"]
        family_id = record["family_id"]
        partition = record["partition"]
        text = record["text"]

        if (
            not isinstance(record_id, str)
            or not record_id
            or not isinstance(family_id, str)
            or not family_id
            or not isinstance(text, str)
            or not text.strip()
        ):
            raise ValueError("Invalid dataset record.")

        if partition not in plan["partitions"]:
            raise ValueError("Unknown partition.")

        if record_id in record_ids:
            raise ValueError("Duplicate record ID.")

        record_ids.add(record_id)

        if family_id in family_partition:
            if family_partition[family_id] != partition:
                raise ValueError(
                    "Family leakage across partitions."
                )
        else:
            family_partition[family_id] = partition

        normalized_text = " ".join(
            text.casefold().split()
        )

        if normalized_text in text_partition:
            if text_partition[normalized_text] != partition:
                raise ValueError(
                    "Identical text across partitions."
                )
        else:
            text_partition[normalized_text] = partition

        counts[partition] += 1

    for partition, expected_count in (
        plan["partitions"].items()
    ):
        if counts[partition] != expected_count:
            raise ValueError(
                f"{partition}: expected {expected_count}, "
                f"found {counts[partition]}"
            )

    if len(records) != plan["target_records"]:
        raise ValueError("Incorrect total record count.")

    return {
        "records": len(records),
        "families": len(family_partition),
        "partition_counts": dict(counts),
        "family_leakage": 0,
        "cross_partition_text_duplicates": 0,
    }


def main():
    plan = read_json(PLAN_PATH)

    label_path = ROOT / plan["label_config"]
    labels = read_json(label_path)

    result = validate_plan(plan, labels)

    print("DESKTOP DATASET BLUEPRINT")
    print("=" * 50)

    print("Target records:", result["target_records"])
    print("Intent labels:", result["intent_count"])
    print("BIO tags:", result["slot_tag_count"])
    print("Partitions:", result["partition_count"])

    print("\nSPLIT PLAN")

    for name, count in plan["partitions"].items():
        print(f"{name}: {count}")

    print("\nSplit unit:", plan["split_unit"])

    print("\nDESKTOP DATASET PLAN: PASSED")
    print("No synthetic records were generated.")


if __name__ == "__main__":
    main()
