
from copy import deepcopy

import pytest

from scripts.check_desktop_dataset_plan import (
    PLAN_PATH,
    ROOT,
    read_json,
    validate_plan,
    validate_future_assignments,
)


@pytest.fixture
def plan_and_labels():
    plan = read_json(PLAN_PATH)
    labels = read_json(ROOT / plan["label_config"])

    return plan, labels


def test_valid_desktop_plan(plan_and_labels):
    plan, labels = plan_and_labels

    result = validate_plan(plan, labels)

    assert result["target_records"] == 12000
    assert result["intent_count"] == 8
    assert result["slot_tag_count"] == 11
    assert result["partition_count"] == 6


def test_partition_total(plan_and_labels):
    plan, _ = plan_and_labels

    assert sum(plan["partitions"].values()) == 12000

    assert plan["partitions"]["fit"] == 6000
    assert plan["partitions"]["verifier_reserve"] == 2000
    assert plan["partitions"]["final_test"] == 2000


def test_wrong_partition_target_rejected(plan_and_labels):
    plan, labels = plan_and_labels

    modified = deepcopy(plan)
    modified["partitions"]["fit"] = 6500

    with pytest.raises(ValueError):
        validate_plan(modified, labels)


def test_missing_intent_rejected(plan_and_labels):
    plan, labels = plan_and_labels

    modified_labels = deepcopy(labels)
    modified_labels["intents"].remove("OOS")

    with pytest.raises(ValueError):
        validate_plan(plan, modified_labels)


def test_wrong_bio_tags_rejected(plan_and_labels):
    plan, labels = plan_and_labels

    modified_labels = deepcopy(labels)
    modified_labels["slot_tags"].remove("B-APP")

    with pytest.raises(ValueError):
        validate_plan(plan, modified_labels)


def test_family_leakage_detected(plan_and_labels):
    plan, _ = plan_and_labels

    records = [
        {
            "record_id": "a",
            "family_id": "family-001",
            "partition": "fit",
            "text": "Open Chrome",
        },
        {
            "record_id": "b",
            "family_id": "family-001",
            "partition": "final_test",
            "text": "Launch Firefox",
        },
    ]

    with pytest.raises(
        ValueError,
        match="Family leakage",
    ):
        validate_future_assignments(records, plan)


def test_duplicate_text_across_splits_detected(
    plan_and_labels,
):
    plan, _ = plan_and_labels

    records = [
        {
            "record_id": "a",
            "family_id": "family-001",
            "partition": "fit",
            "text": "Open Chrome",
        },
        {
            "record_id": "b",
            "family_id": "family-002",
            "partition": "final_test",
            "text": "OPEN   CHROME",
        },
    ]

    with pytest.raises(
        ValueError,
        match="Identical text",
    ):
        validate_future_assignments(records, plan)


def test_duplicate_record_id_detected(plan_and_labels):
    plan, _ = plan_and_labels

    records = [
        {
            "record_id": "duplicate",
            "family_id": "family-001",
            "partition": "fit",
            "text": "Open Chrome",
        },
        {
            "record_id": "duplicate",
            "family_id": "family-002",
            "partition": "fit",
            "text": "Launch Firefox",
        },
    ]

    with pytest.raises(
        ValueError,
        match="Duplicate record ID",
    ):
        validate_future_assignments(records, plan)
