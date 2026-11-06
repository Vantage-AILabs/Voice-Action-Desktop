
from copy import deepcopy
from collections import Counter

import pytest

from scripts.check_desktop_dataset_plan import (
    ROOT,
    PLAN_PATH,
    read_json,
    validate_future_assignments,
)

from scripts.generate_desktop_dataset import (
    OUTPUT_DIR,
    MANIFEST_PATH,
)

from scripts.audit_desktop_dataset import (
    read_jsonl,
    audit_record,
    audit_dataset,
    reconstruct_template,
    select_manual_samples,
)


@pytest.fixture(scope="module")
def saved_dataset():
    plan = read_json(PLAN_PATH)

    labels = read_json(
        ROOT / plan["label_config"]
    )

    manifest = read_json(
        MANIFEST_PATH
    )["families"]

    datasets = {
        partition: read_jsonl(
            OUTPUT_DIR / f"{partition}.jsonl"
        )
        for partition in plan["partitions"]
    }

    families = {
        item["family_id"]: item
        for item in manifest
    }

    return {
        "plan": plan,
        "labels": labels,
        "manifest": manifest,
        "datasets": datasets,
        "families": families,
    }


def find_record(saved, intent, partition="fit"):
    return next(
        record
        for record in saved["datasets"][partition]
        if record["text_label"]["intent"] == intent
    )


def get_family(saved, record):
    return saved["families"][
        record["family_id"]
    ]


# ============================================================
# 1. FULL AUDIT
# ============================================================

def test_full_saved_dataset_audit(saved_dataset):
    saved = saved_dataset

    report = audit_dataset(
        saved["plan"],
        saved["labels"],
        saved["manifest"],
        saved["datasets"],
    )

    assert report["total_records"] == 12000
    assert report["total_families"] == 120

    assert report["unique_normalized_texts"] == 12000

    assert report["family_leakage"] == 0

    assert (
        report["cross_partition_text_duplicates"]
        == 0
    )

    assert report["verified_character_offsets"]
    assert report["verified_template_reconstruction"]


# ============================================================
# 2. SAVED SPLIT COUNTS
# ============================================================

def test_saved_partition_counts(saved_dataset):
    saved = saved_dataset

    for partition, expected_count in (
        saved["plan"]["partitions"].items()
    ):
        assert (
            len(saved["datasets"][partition])
            == expected_count
        )


# ============================================================
# 3. ALL INTENTS REPRESENTED
# ============================================================

def test_all_intents_in_each_partition(saved_dataset):
    saved = saved_dataset

    expected_intents = set(
        saved["labels"]["intents"]
    )

    for records in saved["datasets"].values():
        actual_intents = {
            record["text_label"]["intent"]
            for record in records
        }

        assert actual_intents == expected_intents


# ============================================================
# 4. EXACT TEMPLATE RECONSTRUCTION
# ============================================================

def test_template_reconstruction(saved_dataset):
    saved = saved_dataset

    for intent in saved["labels"]["intents"]:
        record = find_record(saved, intent)
        family = get_family(saved, record)

        result = reconstruct_template(
            record,
            family,
        )

        assert "prefix" in result
        assert "suffix" in result
        assert isinstance(result["values"], dict)


# ============================================================
# 5. CORRUPTED CHARACTER OFFSET
# ============================================================

def test_wrong_slot_offset_rejected(saved_dataset):
    saved = saved_dataset

    record = deepcopy(
        find_record(saved, "COPY_FILE")
    )

    record["text_label"]["slots"][0]["start"] += 1

    family = get_family(saved, record)

    with pytest.raises(
        ValueError,
        match="Slot value/offset mismatch",
    ):
        audit_record(
            record,
            family,
            saved["plan"],
            saved["labels"],
        )


# ============================================================
# 6. INTENT LABEL MISMATCH
# ============================================================

def test_wrong_intent_rejected(saved_dataset):
    saved = saved_dataset

    record = deepcopy(
        find_record(saved, "MOVE_FILE")
    )

    record["text_label"]["intent"] = "COPY_FILE"

    family = get_family(saved, record)

    with pytest.raises(
        ValueError,
        match="Intent/family mismatch",
    ):
        audit_record(
            record,
            family,
            saved["plan"],
            saved["labels"],
        )


# ============================================================
# 7. FAMILY ID MISMATCH
# ============================================================

def test_wrong_family_rejected(saved_dataset):
    saved = saved_dataset

    record = deepcopy(
        find_record(saved, "OPEN_APP")
    )

    original_family = get_family(saved, record)

    record["family_id"] = (
        "desktop-fake-family"
    )

    with pytest.raises(
        ValueError,
        match="Family ID mismatch",
    ):
        audit_record(
            record,
            original_family,
            saved["plan"],
            saved["labels"],
        )


# ============================================================
# 8. REFERENCE TEXT MUST MATCH
# ============================================================

def test_reference_text_mismatch_rejected(saved_dataset):
    saved = saved_dataset

    record = deepcopy(
        find_record(saved, "FIND_FILE")
    )

    record["reference_text"] = "incorrect text"

    family = get_family(saved, record)

    with pytest.raises(
        ValueError,
        match="Reference text mismatch",
    ):
        audit_record(
            record,
            family,
            saved["plan"],
            saved["labels"],
        )


# ============================================================
# 9. NEGATIVE COMMAND MUST NOT HAVE EXECUTABLE SLOTS
# ============================================================

def test_no_action_with_slot_rejected(saved_dataset):
    saved = saved_dataset

    record = deepcopy(
        find_record(saved, "NO_ACTION")
    )

    record["text_label"]["slots"] = [{
        "slot_type": "APP",
        "start": 0,
        "end": 2,
        "value": record["text"][:2],
    }]

    family = get_family(saved, record)

    with pytest.raises(
        ValueError,
        match="NO_ACTION/OOS must have no executable slots",
    ):
        audit_record(
            record,
            family,
            saved["plan"],
            saved["labels"],
        )


# ============================================================
# 10. TEMPLATE SURFACE TAMPERING
# ============================================================

def test_unknown_surface_rejected(saved_dataset):
    saved = saved_dataset

    record = deepcopy(
        find_record(saved, "OPEN_APP")
    )

    record["text"] = "open UnknownDesktopApplication"
    record["reference_text"] = record["text"]

    family = get_family(saved, record)

    with pytest.raises(ValueError):
        audit_record(
            record,
            family,
            saved["plan"],
            saved["labels"],
        )


# ============================================================
# 11. MANUAL SAMPLE MUST ONLY USE FIT
# ============================================================

def test_manual_sample_uses_fit_only(saved_dataset):
    saved = saved_dataset

    samples = select_manual_samples(
        fit_records=saved["datasets"]["fit"],
        intents=saved["labels"]["intents"],
        seed=2026,
        per_intent=5,
    )

    assert len(samples) == 40

    counts = Counter(
        sample["intent"]
        for sample in samples
    )

    assert all(
        count == 5
        for count in counts.values()
    )

    fit_ids = {
        record["record_id"]
        for record in saved["datasets"]["fit"]
    }

    assert all(
        sample["record_id"] in fit_ids
        for sample in samples
    )


# ============================================================
# 12. MANUAL SAMPLE DETERMINISM
# ============================================================

def test_manual_sample_is_deterministic(saved_dataset):
    saved = saved_dataset

    first = select_manual_samples(
        saved["datasets"]["fit"],
        saved["labels"]["intents"],
        seed=2026,
    )

    second = select_manual_samples(
        saved["datasets"]["fit"],
        saved["labels"]["intents"],
        seed=2026,
    )

    assert first == second


# ============================================================
# 13. CROSS-PARTITION TEXT LEAKAGE
# ============================================================

def test_cross_partition_duplicate_rejected(saved_dataset):
    saved = saved_dataset

    fit_record = deepcopy(
        saved["datasets"]["fit"][0]
    )

    test_record = deepcopy(
        saved["datasets"]["final_test"][0]
    )

    test_record["text"] = fit_record["text"]

    with pytest.raises(
        ValueError,
        match="Identical text",
    ):
        validate_future_assignments(
            [fit_record, test_record],
            saved["plan"],
        )


# ============================================================
# 14. ORIGINAL GOAL INTEGRITY
# ============================================================

def test_original_goal_mismatch_rejected(saved_dataset):
    saved = saved_dataset

    record = deepcopy(
        find_record(saved, "RENAME_FILE")
    )

    record["original_goal"]["intent"] = "MOVE_FILE"

    family = get_family(saved, record)

    with pytest.raises(
        ValueError,
        match="Original goal intent mismatch",
    ):
        audit_record(
            record,
            family,
            saved["plan"],
            saved["labels"],
        )
