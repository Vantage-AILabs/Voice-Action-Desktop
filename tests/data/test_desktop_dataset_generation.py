
import json
from collections import Counter

import pytest

from scripts.check_desktop_dataset_plan import (
    PLAN_PATH,
    ROOT,
    read_json,
    validate_future_assignments,
)

from scripts.generate_desktop_dataset import (
    NON_EXECUTABLE_INTENTS,
    SLOT_TYPES,
    TEMPLATES,
    generate_dataset,
    normalize_text,
    render_template,
    save_dataset,
)


# ============================================================
# SHARED FIXTURE
# ============================================================

@pytest.fixture(scope="module")
def generated():
    plan = read_json(PLAN_PATH)

    labels = read_json(
        ROOT / plan["label_config"]
    )

    records, manifest, report = (
        generate_dataset(plan, labels)
    )

    return {
        "plan": plan,
        "labels": labels,
        "records": records,
        "manifest": manifest,
        "report": report,
    }


# ============================================================
# 1. TEMPLATE BANK TESTS
# ============================================================

def test_template_bank_size():
    assert len(TEMPLATES) == 8

    assert all(
        len(templates) == 15
        for templates in TEMPLATES.values()
    )

    assert sum(
        len(templates)
        for templates in TEMPLATES.values()
    ) == 120


def test_family_manifest(generated):
    manifest = generated["manifest"]

    assert len(manifest) == 120

    family_ids = [
        item["family_id"]
        for item in manifest
    ]

    assert len(family_ids) == len(set(family_ids))

    counts = Counter(
        item["partition"]
        for item in manifest
    )

    assert len(counts) == 6

    assert all(
        count == 20
        for count in counts.values()
    )


def test_each_intent_has_fifteen_families(generated):
    counts = Counter(
        item["intent"]
        for item in generated["manifest"]
    )

    assert len(counts) == 8

    assert all(
        count == 15
        for count in counts.values()
    )


# ============================================================
# 2. DATASET SIZE AND SPLIT TESTS
# ============================================================

def test_partition_record_counts(generated):
    records = generated["records"]
    plan = generated["plan"]

    for partition, target in (
        plan["partitions"].items()
    ):
        assert len(records[partition]) == target

    assert sum(
        len(items)
        for items in records.values()
    ) == 12000


def test_every_partition_contains_all_intents(generated):
    for records in generated["records"].values():
        intents = {
            item["text_label"]["intent"]
            for item in records
        }

        assert len(intents) == 8


def test_no_family_or_text_leakage(generated):
    records = [
        item
        for split_records in (
            generated["records"].values()
        )
        for item in split_records
    ]

    result = validate_future_assignments(
        records,
        generated["plan"],
    )

    assert result["records"] == 12000
    assert result["families"] == 120
    assert result["family_leakage"] == 0

    assert (
        result["cross_partition_text_duplicates"]
        == 0
    )


def test_all_normalized_texts_are_unique(generated):
    records = [
        item
        for split_records in (
            generated["records"].values()
        )
        for item in split_records
    ]

    normalized = [
        normalize_text(item["text"])
        for item in records
    ]

    assert len(normalized) == len(
        set(normalized)
    )


# ============================================================
# 3. CHARACTER OFFSET AND SLOT TESTS
# ============================================================

def test_all_generated_slot_offsets(generated):
    for records in generated["records"].values():
        for record in records:
            text = record["text"]
            slots = record["text_label"]["slots"]

            for slot in slots:
                start = slot["start"]
                end = slot["end"]

                assert (
                    text[start:end]
                    == slot["value"]
                )

                assert slot["slot_type"] in SLOT_TYPES

                assert 0 <= start < end <= len(text)


def test_negative_and_oos_have_no_slots(generated):
    counts = Counter()

    for records in generated["records"].values():
        for record in records:
            intent = record["text_label"]["intent"]

            if intent in NON_EXECUTABLE_INTENTS:
                assert (
                    record["text_label"]["slots"]
                    == []
                )

                counts[intent] += 1

    assert counts["NO_ACTION"] > 0
    assert counts["OOS"] > 0


# ============================================================
# 4. PREFIX AND SUFFIX OFFSET TEST
# ============================================================

def test_rendering_offsets_with_prefix():
    text, slots = render_template(
        template=(
            "copy {SOURCE} to {DESTINATION}"
        ),
        values={
            "SOURCE": "notes.txt",
            "DESTINATION": "Archive",
        },
        intent="COPY_FILE",
        prefix="hey assistant, ",
        suffix=" please",
    )

    assert text == (
        "hey assistant, "
        "copy notes.txt to Archive please"
    )

    # Corrected zero-based, end-exclusive offsets.
    assert slots == [
        {
            "slot_type": "SOURCE",
            "start": 20,
            "end": 29,
            "value": "notes.txt",
        },
        {
            "slot_type": "DESTINATION",
            "start": 33,
            "end": 40,
            "value": "Archive",
        },
    ]

    # Verify the exact source sentence.
    assert text[20:29] == "notes.txt"
    assert text[33:40] == "Archive"

    # Verify the generated offsets directly.
    for slot in slots:
        assert (
            text[slot["start"]:slot["end"]]
            == slot["value"]
        )


# ============================================================
# 5. REPEATED VALUE OFFSETS
# ============================================================

def test_repeated_values_use_correct_offsets():
    text, slots = render_template(
        template="copy {SOURCE} to {DESTINATION}",
        values={
            "SOURCE": "Archive",
            "DESTINATION": "Archive",
        },
        intent="COPY_FILE",
    )

    assert text == "copy Archive to Archive"

    assert len(slots) == 2

    assert slots[0]["start"] == 5
    assert slots[0]["end"] == 12

    assert slots[1]["start"] == 16
    assert slots[1]["end"] == 23

    assert text[5:12] == "Archive"
    assert text[16:23] == "Archive"


# ============================================================
# 6. NEGATED COMMAND LABELS
# ============================================================

def test_negated_template_has_no_executable_slots():
    text, slots = render_template(
        template="do not move {SOURCE} to {DESTINATION}",
        values={
            "SOURCE": "notes.txt",
            "DESTINATION": "Archive",
        },
        intent="NO_ACTION",
    )

    assert text == (
        "do not move notes.txt to Archive"
    )

    assert slots == []


# ============================================================
# 7. INVALID PLACEHOLDER
# ============================================================

def test_unknown_placeholder_rejected():
    with pytest.raises(
        ValueError,
        match="Missing value",
    ):
        render_template(
            template="open {APP}",
            values={},
            intent="OPEN_APP",
        )


# ============================================================
# 8. REPRODUCIBILITY
# ============================================================

def test_generation_is_deterministic(generated):
    records_again, manifest_again, report_again = (
        generate_dataset(
            generated["plan"],
            generated["labels"],
        )
    )

    assert manifest_again == generated["manifest"]
    assert report_again == generated["report"]

    assert records_again == generated["records"]


# ============================================================
# 9. DATASET EXPORT
# ============================================================

def test_dataset_export(generated, tmp_path):
    output_dir = tmp_path / "desktop"
    report_path = (
        tmp_path / "generation_report.json"
    )
    manifest_path = (
        tmp_path / "manifest.json"
    )

    save_dataset(
        generated["records"],
        generated["manifest"],
        generated["report"],
        output_dir=output_dir,
        report_path=report_path,
        manifest_path=manifest_path,
    )

    assert report_path.exists()
    assert manifest_path.exists()

    for partition, expected in (
        generated["plan"]["partitions"].items()
    ):
        path = output_dir / f"{partition}.jsonl"

        assert path.exists()

        with path.open(
            encoding="utf-8"
        ) as file:
            count = sum(
                1
                for line in file
                if line.strip()
            )

        assert count == expected

    saved_report = json.loads(
        report_path.read_text(
            encoding="utf-8"
        )
    )

    assert saved_report["total_records"] == 12000
    assert saved_report["total_families"] == 120
