
import json
import random
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path

from scripts.check_desktop_dataset_plan import (
    ROOT,
    PLAN_PATH,
    read_json,
    validate_plan,
    validate_future_assignments,
)

from scripts.generate_desktop_dataset import (
    OUTPUT_DIR,
    MANIFEST_PATH,
    PLACEHOLDER,
    PREFIXES,
    SUFFIXES,
    POOLS,
    SLOT_TYPES,
    NON_EXECUTABLE_INTENTS,
    build_family_manifest,
    normalize_text,
    render_template,
)


REPORT_PATH = (
    ROOT / "data/reports/desktop_dataset_audit.json"
)

SAMPLE_PATH = (
    ROOT / "data/reports/desktop_manual_review_sample.jsonl"
)

EXPECTED_TOTAL = 12000
EXPECTED_FAMILIES = 120


# ============================================================
# FILE HELPERS
# ============================================================

def read_jsonl(path):
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(path)

    records = []

    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, 1):
            if not line.strip():
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON: {path}, "
                    f"line {line_number}"
                ) from exc

            records.append(record)

    return records


def write_json(path, content):
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    path.write_text(
        json.dumps(
            content,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )


def write_jsonl(path, records):
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with path.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(
                json.dumps(
                    record,
                    ensure_ascii=False,
                ) + "\n"
            )


# ============================================================
# TEMPLATE RECONSTRUCTION
# ============================================================

@lru_cache(maxsize=None)
def compile_template(template):
    """
    Convert a template into an anchored regular expression.

    Example:
        copy {SOURCE} to {DESTINATION}

    The expression captures both placeholder values.
    """

    parts = []
    cursor = 0
    placeholder_names = []

    for match in PLACEHOLDER.finditer(template):
        name = match.group(1)

        if name in placeholder_names:
            raise ValueError(
                f"Repeated placeholder: {name}"
            )

        parts.append(
            re.escape(
                template[cursor:match.start()]
            )
        )

        parts.append(
            f"(?P<{name}>.+?)"
        )

        placeholder_names.append(name)
        cursor = match.end()

    parts.append(
        re.escape(template[cursor:])
    )

    return re.compile(
        r"\A" + "".join(parts) + r"\Z"
    )


def allowed_pool(name, placeholder_names):
    if name == "NEW_NAME":
        pool_name = (
            "FILE_NEW_NAME"
            if "SOURCE" in placeholder_names
            else "FOLDER_NAME"
        )

    else:
        pool_name = name

    if pool_name not in POOLS:
        raise ValueError(
            f"Unknown placeholder pool: {pool_name}"
        )

    return POOLS[pool_name]


def reconstruct_template(record, family):
    """
    Verify that the saved text and gold slots can be
    reproduced exactly from the assigned template.

    This is independent of the saved generator metadata.

    Checks:
      - Correct template
      - Valid prefix and suffix
      - Placeholder values from approved pools
      - Exact original text
      - Exact character offsets
    """

    text = record["text"]
    gold_slots = record["text_label"]["slots"]

    template = family["template"]
    intent = family["intent"]

    pattern = compile_template(template)

    prefixes = sorted(
        set(PREFIXES),
        key=lambda item: (-len(item), item),
    )

    suffixes = sorted(
        set(SUFFIXES),
        key=lambda item: (-len(item), item),
    )

    for prefix in prefixes:
        if not text.startswith(prefix):
            continue

        remainder = text[len(prefix):]

        for suffix in suffixes:
            if suffix and not remainder.endswith(suffix):
                continue

            core = (
                remainder[:-len(suffix)]
                if suffix
                else remainder
            )

            match = pattern.fullmatch(core)

            if match is None:
                continue

            values = match.groupdict()
            names = set(values)

            if not all(
                value in allowed_pool(name, names)
                for name, value in values.items()
            ):
                continue

            generated_text, generated_slots = (
                render_template(
                    template=template,
                    values=values,
                    intent=intent,
                    prefix=prefix,
                    suffix=suffix,
                )
            )

            if (
                generated_text == text
                and generated_slots == gold_slots
            ):
                return {
                    "prefix": prefix,
                    "suffix": suffix,
                    "values": values,
                }

    raise ValueError(
        "Template reconstruction failed."
    )


# ============================================================
# VALIDATE ONE SAVED RECORD
# ============================================================

def audit_record(record, family, plan, labels):
    """
    Validate one exported Desktop NLU example.

    No file operations or model training are performed.
    """

    record_id = record["record_id"]

    if record.get("schema_version") != "0.1":
        raise ValueError("Invalid schema version.")

    if record.get("dataset") != plan["dataset"]:
        raise ValueError("Incorrect dataset name.")

    if record["family_id"] != family["family_id"]:
        raise ValueError("Family ID mismatch.")

    if record["partition"] != family["partition"]:
        raise ValueError("Family partition mismatch.")

    if record.get("text_source") != "reference":
        raise ValueError("Incorrect text source.")

    if record.get("label_status") != "synthetic_gold":
        raise ValueError("Incorrect label status.")

    text = record["text"]

    if not isinstance(text, str) or not text.strip():
        raise ValueError("Empty or invalid text.")

    if record["reference_text"] != text:
        raise ValueError("Reference text mismatch.")

    label = record["text_label"]
    intent = label["intent"]
    slots = label["slots"]

    if intent != family["intent"]:
        raise ValueError("Intent/family mismatch.")

    if intent not in labels["intents"]:
        raise ValueError("Unknown intent.")

    if not isinstance(slots, list):
        raise ValueError("Invalid slot list.")

    if label.get("missing_fields") != []:
        raise ValueError(
            "Unexpected synthetic missing fields."
        )

    # --------------------------------------------------------
    # PROVENANCE AND RECORD ID
    # --------------------------------------------------------

    provenance = record["provenance"]
    sample_index = provenance["sample_index"]

    if (
        type(sample_index) is not int
        or not 0 <= sample_index < family["target_records"]
    ):
        raise ValueError("Invalid family sample index.")

    expected_id = (
        f"desktop-{family['partition']}-"
        f"{intent.lower()}-"
        f"{family['template_index']:02d}-"
        f"{sample_index:04d}"
    )

    if record_id != expected_id:
        raise ValueError("Record ID mismatch.")

    if provenance.get("generator") != "desktop_synthetic_v1":
        raise ValueError("Generator version mismatch.")

    if provenance.get("seed") != plan["random_seed"]:
        raise ValueError("Random seed mismatch.")

    if provenance.get("template_family") != family["family_id"]:
        raise ValueError("Provenance family mismatch.")

    if provenance.get("template_index") != family["template_index"]:
        raise ValueError("Template index mismatch.")

    if provenance.get("template") != family["template"]:
        raise ValueError("Template metadata mismatch.")

    # --------------------------------------------------------
    # CHARACTER OFFSETS AND ENTITY TYPES
    # --------------------------------------------------------

    tag_types = {
        tag[2:]
        for tag in labels["slot_tags"]
        if tag.startswith("B-")
    }

    previous_end = 0

    for slot in slots:
        slot_type = slot["slot_type"]
        start = slot["start"]
        end = slot["end"]

        if slot_type not in SLOT_TYPES:
            raise ValueError("Invalid Desktop slot type.")

        if slot_type not in tag_types:
            raise ValueError("Slot type missing from BIO labels.")

        if (
            type(start) is not int
            or type(end) is not int
        ):
            raise ValueError("Non-integer slot offsets.")

        if not 0 <= start < end <= len(text):
            raise ValueError("Invalid slot offsets.")

        if start < previous_end:
            raise ValueError("Overlapping or unordered slots.")

        if text[start:end] != slot["value"]:
            raise ValueError("Slot value/offset mismatch.")

        previous_end = end

    # --------------------------------------------------------
    # REQUIRED SLOTS
    # --------------------------------------------------------

    template_placeholders = [
        match.group(1)
        for match in PLACEHOLDER.finditer(
            family["template"]
        )
    ]

    if intent in NON_EXECUTABLE_INTENTS:
        if slots:
            raise ValueError(
                "NO_ACTION/OOS must have no executable slots."
            )

    else:
        expected_types = Counter(
            name
            for name in template_placeholders
            if name in SLOT_TYPES
        )

        actual_types = Counter(
            slot["slot_type"]
            for slot in slots
        )

        if actual_types != expected_types:
            raise ValueError(
                "Required slot types/counts mismatch."
            )

    # --------------------------------------------------------
    # ORIGINAL GOAL
    # --------------------------------------------------------

    original_goal = record["original_goal"]

    if original_goal["intent"] != intent:
        raise ValueError("Original goal intent mismatch.")

    expected_goal_values = [
        {
            "slot_type": slot["slot_type"],
            "value": slot["value"],
        }
        for slot in slots
    ]

    if (
        original_goal["slot_values"]
        != expected_goal_values
    ):
        raise ValueError(
            "Original goal/slot values mismatch."
        )

    # --------------------------------------------------------
    # INDEPENDENT TEMPLATE CHECK
    # --------------------------------------------------------

    reconstruction = reconstruct_template(
        record,
        family,
    )

    return reconstruction


# ============================================================
# AUDIT ALL SIX EXPORTED SPLITS
# ============================================================

def audit_dataset(
    plan,
    labels,
    manifest,
    datasets,
):
    validate_plan(plan, labels)

    expected_manifest = build_family_manifest(plan)

    if manifest != expected_manifest:
        raise ValueError(
            "Saved family manifest differs from the plan."
        )

    if len(manifest) != EXPECTED_FAMILIES:
        raise ValueError("Incorrect number of families.")

    families = {
        item["family_id"]: item
        for item in manifest
    }

    if len(families) != EXPECTED_FAMILIES:
        raise ValueError("Duplicate family IDs.")

    all_records = []
    normalized_texts = set()

    family_counts = Counter()
    family_indices = {}

    partition_reports = {}

    for partition, expected_count in (
        plan["partitions"].items()
    ):
        if partition not in datasets:
            raise ValueError(
                f"Missing partition: {partition}"
            )

        records = datasets[partition]

        if len(records) != expected_count:
            raise ValueError(
                f"{partition}: expected {expected_count}, "
                f"found {len(records)}"
            )

        intent_counts = Counter()
        slot_counts = Counter()
        prefix_counts = Counter()
        suffix_counts = Counter()

        for record in records:
            record_id = record.get(
                "record_id", "<missing>"
            )

            try:
                family_id = record["family_id"]

                if family_id not in families:
                    raise ValueError("Unknown family ID.")

                family = families[family_id]

                if record["partition"] != partition:
                    raise ValueError(
                        "File/record partition mismatch."
                    )

                reconstruction = audit_record(
                    record,
                    family,
                    plan,
                    labels,
                )

            except (
                ValueError,
                KeyError,
                TypeError,
            ) as exc:
                raise ValueError(
                    f"{partition}/{record_id}: {exc}"
                ) from exc

            normalized = normalize_text(
                record["text"]
            )

            if normalized in normalized_texts:
                raise ValueError(
                    f"Duplicate normalized text: {record_id}"
                )

            normalized_texts.add(normalized)

            all_records.append(record)

            intent = record["text_label"]["intent"]

            intent_counts[intent] += 1
            family_counts[family_id] += 1

            family_indices.setdefault(
                family_id, set()
            ).add(
                record["provenance"]["sample_index"]
            )

            for slot in record["text_label"]["slots"]:
                slot_counts[slot["slot_type"]] += 1

            prefix_counts[
                reconstruction["prefix"]
            ] += 1

            suffix_counts[
                reconstruction["suffix"]
            ] += 1

        if set(intent_counts) != set(labels["intents"]):
            raise ValueError(
                f"{partition}: missing intent coverage."
            )

        partition_reports[partition] = {
            "records": len(records),
            "families": len({
                record["family_id"]
                for record in records
            }),
            "intent_counts": dict(
                sorted(intent_counts.items())
            ),
            "slot_counts": dict(
                sorted(slot_counts.items())
            ),
            "unique_prefixes": len(prefix_counts),
            "unique_suffixes": len(suffix_counts),
        }

    if set(datasets) != set(plan["partitions"]):
        raise ValueError(
            "Unexpected additional partitions."
        )

    if len(all_records) != EXPECTED_TOTAL:
        raise ValueError(
            "Incorrect total exported record count."
        )

    # --------------------------------------------------------
    # FAMILY COUNTS AND SAMPLE INDICES
    # --------------------------------------------------------

    for family in manifest:
        family_id = family["family_id"]
        expected_count = family["target_records"]

        if family_counts[family_id] != expected_count:
            raise ValueError(
                f"Family count mismatch: {family_id}"
            )

        expected_indices = set(
            range(expected_count)
        )

        if (
            family_indices.get(family_id, set())
            != expected_indices
        ):
            raise ValueError(
                f"Missing or duplicate sample indices: "
                f"{family_id}"
            )

    # --------------------------------------------------------
    # CROSS-PARTITION LEAKAGE CHECK
    # --------------------------------------------------------

    assignment_report = validate_future_assignments(
        all_records,
        plan,
    )

    return {
        "schema_version": "0.1",
        "dataset": plan["dataset"],
        "audit": "desktop_dataset_v1",
        "total_records": len(all_records),
        "total_families": len(families),
        "unique_normalized_texts": len(normalized_texts),
        "verified_character_offsets": True,
        "verified_template_reconstruction": True,
        "verified_original_goals": True,
        "family_leakage": assignment_report[
            "family_leakage"
        ],
        "cross_partition_text_duplicates": (
            assignment_report[
                "cross_partition_text_duplicates"
            ]
        ),
        "partitions": partition_reports,
    }


# ============================================================
# MANUAL QUALITY REVIEW SAMPLE
# ============================================================

def select_manual_samples(
    fit_records,
    intents,
    seed=2026,
    per_intent=5,
):
    """
    Sample only from FIT.

    Do not expose final_test examples for inspection
    or development-time template tuning.
    """

    rng = random.Random(seed)
    samples = []

    for intent in intents:
        candidates = [
            record
            for record in fit_records
            if record["text_label"]["intent"] == intent
        ]

        if len(candidates) < per_intent:
            raise ValueError(
                f"Not enough samples for {intent}."
            )

        selected = rng.sample(
            candidates,
            per_intent,
        )

        for record in selected:
            samples.append({
                "record_id": record["record_id"],
                "family_id": record["family_id"],
                "text": record["text"],
                "intent": intent,
                "slots": record["text_label"]["slots"],
            })

    return samples


# ============================================================
# MAIN
# ============================================================

def main():
    plan = read_json(PLAN_PATH)

    labels = read_json(
        ROOT / plan["label_config"]
    )

    manifest_file = read_json(
        MANIFEST_PATH
    )

    manifest = manifest_file["families"]

    datasets = {
        partition: read_jsonl(
            OUTPUT_DIR / f"{partition}.jsonl"
        )
        for partition in plan["partitions"]
    }

    report = audit_dataset(
        plan,
        labels,
        manifest,
        datasets,
    )

    samples = select_manual_samples(
        fit_records=datasets["fit"],
        intents=labels["intents"],
        seed=plan["random_seed"],
        per_intent=5,
    )

    write_json(
        REPORT_PATH,
        report,
    )

    write_jsonl(
        SAMPLE_PATH,
        samples,
    )

    print("=" * 60)
    print("DESKTOP DATASET QUALITY AUDIT")
    print("=" * 60)

    for partition, details in (
        report["partitions"].items()
    ):
        print(f"\nSPLIT: {partition}")
        print("Records:", details["records"])
        print("Families:", details["families"])
        print(
            "Unique prefixes:",
            details["unique_prefixes"]
        )
        print(
            "Unique suffixes:",
            details["unique_suffixes"]
        )
        print(
            "Intent counts:",
            details["intent_counts"]
        )

    print(
        "\nTOTAL RECORDS:",
        report["total_records"]
    )
    print(
        "TOTAL FAMILIES:",
        report["total_families"]
    )
    print(
        "UNIQUE TEXTS:",
        report["unique_normalized_texts"]
    )
    print(
        "FAMILY LEAKAGE:",
        report["family_leakage"]
    )
    print(
        "CROSS-PARTITION TEXT DUPLICATES:",
        report["cross_partition_text_duplicates"]
    )

    print(
        "MANUAL REVIEW SAMPLE COUNT:",
        len(samples)
    )

    print("\nAudit report:", REPORT_PATH)
    print("Manual sample:", SAMPLE_PATH)

    print("\nDESKTOP DATASET QUALITY AUDIT: PASSED")


if __name__ == "__main__":
    main()
