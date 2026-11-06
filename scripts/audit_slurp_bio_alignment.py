
import json
from collections import Counter
from pathlib import Path

from transformers import AutoTokenizer


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data/processed/slurp"
LABEL_PATH = ROOT / "configs/nlu/slurp_labels.json"
REPORT_DIR = ROOT / "data/reports"

SPLITS = ("train", "devel", "test")

MODELS = {
    "distilbert": "distilbert/distilbert-base-uncased",
    "deberta": "microsoft/deberta-v3-base",
}

MAX_LENGTH = 128
BATCH_SIZE = 128

EXPECTED_COUNTS = {
    "train": 11471,
    "devel": 2030,
    "test": 2963,
}


# ============================================================
# FILE HELPERS
# ============================================================

def read_jsonl(path):
    records = []

    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON: {path}, line {line_number}"
                ) from exc

    return records


def write_jsonl(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(
                json.dumps(
                    record,
                    ensure_ascii=False,
                ) + "\n"
            )


# ============================================================
# GOLD RECORD VALIDATION
# ============================================================

def validate_record(record, config, split):
    text = record["text"]
    label = record["text_label"]

    if not isinstance(text, str) or not text.strip():
        raise ValueError("Empty or invalid text.")

    if record["partition"] != split:
        raise ValueError("Dataset partition mismatch.")

    if record["reference_text"] != text:
        raise ValueError("Reference text mismatch.")

    if record["text_source"] != "reference":
        raise ValueError("Unexpected text source.")

    if label["intent"] not in config["intents"]:
        raise ValueError("Unknown intent label.")

    slots = label["slots"]

    if not isinstance(slots, list):
        raise ValueError("Invalid slots list.")

    ordered = sorted(
        slots,
        key=lambda slot: (
            slot["start"],
            slot["end"],
        ),
    )

    previous_end = 0

    for slot in ordered:
        slot_type = slot["slot_type"]
        start = slot["start"]
        end = slot["end"]

        if slot_type not in config["entity_types"]:
            raise ValueError("Unknown entity type.")

        if type(start) is not int or type(end) is not int:
            raise ValueError("Offsets must be integers.")

        if not 0 <= start < end <= len(text):
            raise ValueError("Invalid character offsets.")

        if start < previous_end:
            raise ValueError("Overlapping gold entities.")

        if text[start:end] != slot["value"]:
            raise ValueError("Slot value/offset mismatch.")

        previous_end = end

    return ordered


# ============================================================
# TOKEN OFFSET HELPERS
# ============================================================

def trim_token_whitespace(text, start, end):
    """
    Ignore boundary whitespace for BIO alignment.

    Does not change tokenizer input_ids, raw offsets,
    gold spans, or the original sentence.
    """
    if not 0 <= start <= end <= len(text):
        raise ValueError("Invalid tokenizer offset.")

    while start < end and text[start].isspace():
        start += 1

    while end > start and text[end - 1].isspace():
        end -= 1

    return start, end


def nonspace_positions(text, start, end):
    return {
        position
        for position in range(start, end)
        if not text[position].isspace()
    }


def without_whitespace(text):
    return "".join(
        char for char in text
        if not char.isspace()
    )


# ============================================================
# GOLD SPANS -> TOKEN BIO LABELS
# ============================================================

def align_gold_to_tokens(
    text,
    slots,
    offsets,
    tag_to_id,
    max_length=MAX_LENGTH,
    token_strings=None,
):
    """
    Convert gold character spans to token BIO labels.

    Supports DistilBERT and DeBERTa fast tokenizers.

    Handles:
      - Special tokens
      - Subword tokens
      - Leading/trailing whitespace in offsets
      - Redundant standalone SentencePiece '▁' tokens

    A standalone '▁' token is ignored ONLY when all
    its non-whitespace character positions are covered
    by another non-marker token.

    Unexpected real overlaps and incomplete entity
    coverage remain audit errors.
    """

    if token_strings is not None:
        if len(token_strings) != len(offsets):
            raise ValueError(
                "Token strings/offsets length mismatch."
            )

    issues = set()

    if len(offsets) > max_length:
        issues.add("overlength")

    effective_offsets = []
    label_names = []

    whitespace_adjusted_tokens = 0
    whitespace_only_tokens = 0
    redundant_marker_tokens = 0

    # --------------------------------------------------------
    # PASS 1: BUILD EFFECTIVE TOKEN OFFSETS
    # --------------------------------------------------------

    for pair in offsets:
        start = int(pair[0])
        end = int(pair[1])

        # Special tokens such as [CLS] and [SEP].
        if start == end:
            effective_offsets.append(None)
            label_names.append(-100)
            continue

        if not 0 <= start < end <= len(text):
            issues.add("invalid_token_offset")
            effective_offsets.append(None)
            label_names.append(-100)
            continue

        effective_start, effective_end = (
            trim_token_whitespace(
                text,
                start,
                end,
            )
        )

        if (effective_start, effective_end) != (
            start,
            end,
        ):
            whitespace_adjusted_tokens += 1

        if effective_start == effective_end:
            whitespace_only_tokens += 1
            effective_offsets.append(None)
            label_names.append(-100)
            continue

        effective_offsets.append(
            (effective_start, effective_end)
        )
        label_names.append("O")

    # --------------------------------------------------------
    # PASS 2: IDENTIFY VERIFIED REDUNDANT MARKERS
    # --------------------------------------------------------

    if token_strings is not None:
        for index, token_string in enumerate(
            token_strings
        ):
            if token_string != "▁":
                continue

            span = effective_offsets[index]

            if span is None:
                continue

            marker_positions = nonspace_positions(
                text,
                span[0],
                span[1],
            )

            covered_elsewhere = set()

            for other_index, other_span in enumerate(
                effective_offsets
            ):
                if other_index == index:
                    continue

                if other_span is None:
                    continue

                # Do not let another standalone marker
                # justify ignoring this marker.
                if token_strings[other_index] == "▁":
                    continue

                covered_elsewhere.update(
                    nonspace_positions(
                        text,
                        other_span[0],
                        other_span[1],
                    )
                )

            if (
                marker_positions
                and marker_positions.issubset(
                    covered_elsewhere
                )
            ):
                # Ignore only this verified redundant token.
                effective_offsets[index] = None
                label_names[index] = -100
                redundant_marker_tokens += 1

            else:
                # Never discard a marker if its coverage
                # cannot be verified.
                issues.add("unresolved_marker_token")

    # --------------------------------------------------------
    # PASS 3: DETECT REAL TOKEN OFFSET OVERLAPS
    # --------------------------------------------------------

    global_character_coverage = Counter()

    for span in effective_offsets:
        if span is None:
            continue

        positions = nonspace_positions(
            text,
            span[0],
            span[1],
        )

        for position in positions:
            global_character_coverage[position] += 1

    if any(
        count > 1
        for count in global_character_coverage.values()
    ):
        issues.add("overlapping_token_offsets")

    # --------------------------------------------------------
    # PASS 4: LOCATE TOKENS INSIDE GOLD ENTITIES
    # --------------------------------------------------------

    slot_token_indices = [
        [] for _ in slots
    ]

    for token_index, span in enumerate(
        effective_offsets
    ):
        if span is None:
            continue

        start, end = span

        overlapping_slots = [
            slot_index
            for slot_index, slot in enumerate(slots)
            if (
                start < slot["end"]
                and end > slot["start"]
            )
        ]

        if not overlapping_slots:
            continue

        if len(overlapping_slots) != 1:
            issues.add("token_overlaps_multiple_slots")
            continue

        slot_index = overlapping_slots[0]
        slot = slots[slot_index]

        if (
            start < slot["start"]
            or end > slot["end"]
        ):
            issues.add("boundary_crossing")
            continue

        slot_token_indices[slot_index].append(
            token_index
        )

    # --------------------------------------------------------
    # PASS 5: VERIFY EXACT ENTITY COVERAGE
    # --------------------------------------------------------

    for slot_index, slot in enumerate(slots):
        token_indices = slot_token_indices[
            slot_index
        ]

        if not token_indices:
            issues.add("uncovered_entity")
            continue

        expected_positions = nonspace_positions(
            text,
            slot["start"],
            slot["end"],
        )

        actual_coverage = Counter()
        covered_parts = []

        for token_index in token_indices:
            span = effective_offsets[token_index]

            start, end = span

            covered_parts.append(
                text[start:end]
            )

            for position in nonspace_positions(
                text,
                start,
                end,
            ):
                actual_coverage[position] += 1

        exact_positions = (
            set(actual_coverage)
            == expected_positions
        )

        covered_once = all(
            actual_coverage[position] == 1
            for position in expected_positions
        )

        covered_text = "".join(covered_parts)

        gold_text = text[
            slot["start"]:slot["end"]
        ]

        exact_text = (
            without_whitespace(covered_text)
            == without_whitespace(gold_text)
        )

        if not (
            exact_positions
            and covered_once
            and exact_text
        ):
            issues.add("incomplete_entity_coverage")
            continue

        # BIO label assignment.
        slot_type = slot["slot_type"]

        for position, token_index in enumerate(
            token_indices
        ):
            prefix = "B" if position == 0 else "I"
            tag = f"{prefix}-{slot_type}"

            if tag not in tag_to_id:
                issues.add("unknown_bio_tag")
                continue

            label_names[token_index] = tag

    # --------------------------------------------------------
    # PASS 6: CONVERT TAGS TO NUMERIC LABEL IDS
    # --------------------------------------------------------

    label_ids = []

    for tag in label_names:
        if tag == -100:
            label_ids.append(-100)

        elif tag in tag_to_id:
            label_ids.append(tag_to_id[tag])

        else:
            issues.add("unknown_bio_tag")
            label_ids.append(-100)

    return {
        "label_ids": label_ids,
        "issues": sorted(issues),
        "token_count": len(offsets),
        "entity_count": len(slots),
        "whitespace_adjusted_tokens": (
            whitespace_adjusted_tokens
        ),
        "whitespace_only_tokens": (
            whitespace_only_tokens
        ),
        "redundant_marker_tokens": (
            redundant_marker_tokens
        ),
    }


# ============================================================
# STATISTICS
# ============================================================

def percentile(values, fraction):
    if not values:
        return 0

    ordered = sorted(values)

    index = int(
        (len(ordered) - 1) * fraction
    )

    return ordered[index]


# ============================================================
# AUDIT ONE TOKENIZER
# ============================================================

def audit_model(
    model_name,
    model_id,
    datasets,
    config,
):
    print("\n" + "=" * 60)
    print("MODEL:", model_name)
    print("TOKENIZER:", model_id)
    print("=" * 60)

    tokenizer = AutoTokenizer.from_pretrained(
        model_id,
        use_fast=True,
    )

    if not tokenizer.is_fast:
        raise RuntimeError(
            "Fast tokenizer is required."
        )

    tag_to_id = {
        tag: index
        for index, tag in enumerate(
            config["slot_tags"]
        )
    }

    model_report = {
        "tokenizer": model_id,
        "max_length": MAX_LENGTH,
        "alignment_strategy": (
            "whitespace_trim_and_verified_marker_skip"
        ),
        "splits": {},
    }

    review_records = []

    for split in SPLITS:
        records = datasets[split]

        stats = Counter()
        token_lengths = []

        for batch_start in range(
            0,
            len(records),
            BATCH_SIZE,
        ):
            batch = records[
                batch_start:batch_start + BATCH_SIZE
            ]

            texts = [
                record["text"]
                for record in batch
            ]

            encoding = tokenizer(
                texts,
                add_special_tokens=True,
                return_offsets_mapping=True,
                truncation=False,
                padding=False,
            )

            for index, record in enumerate(batch):
                offsets = (
                    encoding["offset_mapping"][index]
                )

                # Fast tokenizer token strings.
                # Necessary to recognize a standalone '▁'.
                token_strings = encoding.tokens(
                    batch_index=index
                )

                result = align_gold_to_tokens(
                    text=record["text"],
                    slots=record["_validated_slots"],
                    offsets=offsets,
                    tag_to_id=tag_to_id,
                    max_length=MAX_LENGTH,
                    token_strings=token_strings,
                )

                stats["total"] += 1
                token_lengths.append(
                    result["token_count"]
                )

                for key in (
                    "whitespace_adjusted_tokens",
                    "whitespace_only_tokens",
                    "redundant_marker_tokens",
                ):
                    stats[key] += result[key]

                if not result["issues"]:
                    stats["ready"] += 1
                    continue

                stats["review"] += 1

                for issue in result["issues"]:
                    stats[issue] += 1

                review_records.append({
                    "model": model_name,
                    "split": split,
                    "record_id": record["record_id"],
                    "slurp_id": record[
                        "provenance"
                    ]["slurp_id"],
                    "issues": result["issues"],
                    "token_count": result["token_count"],
                    "entity_count": result["entity_count"],
                    "text": record["text"],
                    "slots": record["_validated_slots"],
                    "offset_mapping": [
                        list(pair)
                        for pair in offsets
                    ],
                    "token_strings": token_strings,
                })

        excluded_keys = {
            "total",
            "ready",
            "review",
            "whitespace_adjusted_tokens",
            "whitespace_only_tokens",
            "redundant_marker_tokens",
        }

        split_report = {
            "total": stats["total"],
            "ready": stats["ready"],
            "review": stats["review"],
            "max_tokens": max(token_lengths),
            "p50_tokens": percentile(
                token_lengths, 0.50
            ),
            "p95_tokens": percentile(
                token_lengths, 0.95
            ),
            "p99_tokens": percentile(
                token_lengths, 0.99
            ),
            "whitespace_adjusted_tokens": (
                stats["whitespace_adjusted_tokens"]
            ),
            "whitespace_only_tokens": (
                stats["whitespace_only_tokens"]
            ),
            "redundant_marker_tokens": (
                stats["redundant_marker_tokens"]
            ),
            "issue_counts": {
                key: value
                for key, value in stats.items()
                if key not in excluded_keys
            },
        }

        model_report["splits"][split] = (
            split_report
        )

        print(f"\nSPLIT: {split}")
        print("Records:", stats["total"])
        print("BIO-ready:", stats["ready"])
        print("Need review:", stats["review"])
        print(
            "Max token length:",
            max(token_lengths),
        )
        print(
            "P95 token length:",
            split_report["p95_tokens"],
        )
        print(
            "Whitespace-adjusted tokens:",
            stats["whitespace_adjusted_tokens"],
        )
        print(
            "Whitespace-only tokens:",
            stats["whitespace_only_tokens"],
        )
        print(
            "Redundant marker tokens:",
            stats["redundant_marker_tokens"],
        )
        print(
            "Issues:",
            split_report["issue_counts"],
        )

    return model_report, review_records


# ============================================================
# MAIN AUDIT
# ============================================================

def main():
    config = json.loads(
        LABEL_PATH.read_text(
            encoding="utf-8"
        )
    )

    if (
        len(config["intents"]) != 60
        or len(config["entity_types"]) != 55
        or len(config["slot_tags"]) != 111
    ):
        raise ValueError(
            "Unexpected SLURP label configuration."
        )

    datasets = {}
    seen_ids = set()

    for split in SPLITS:
        records = read_jsonl(
            DATA_DIR / f"{split}.jsonl"
        )

        if len(records) != EXPECTED_COUNTS[split]:
            raise ValueError(
                f"Unexpected record count: {split}"
            )

        for record in records:
            record_id = record["record_id"]

            if record_id in seen_ids:
                raise ValueError(
                    "Duplicate record ID across splits."
                )

            seen_ids.add(record_id)

            record["_validated_slots"] = (
                validate_record(
                    record,
                    config,
                    split,
                )
            )

        datasets[split] = records

    report = {
        "schema_version": "0.1",
        "task": "slurp_bio_alignment_audit",
        "max_length": MAX_LENGTH,
        "models": {},
    }

    all_reviews = []

    for model_name, model_id in MODELS.items():
        model_report, reviews = audit_model(
            model_name,
            model_id,
            datasets,
            config,
        )

        report["models"][model_name] = (
            model_report
        )

        all_reviews.extend(reviews)

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    report_path = (
        REPORT_DIR
        / "slurp_bio_alignment_report.json"
    )

    review_path = (
        REPORT_DIR
        / "slurp_bio_alignment_review.jsonl"
    )

    report_path.write_text(
        json.dumps(
            report,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    write_jsonl(
        review_path,
        all_reviews,
    )

    print("\n" + "=" * 60)
    print("BIO ALIGNMENT AUDIT SUMMARY")
    print("=" * 60)

    print(
        "Total model-specific review entries:",
        len(all_reviews),
    )
    print("Report:", report_path)
    print("Review:", review_path)

    if all_reviews:
        print(
            "\nBIO ALIGNMENT AUDIT: REVIEW REQUIRED"
        )
    else:
        print(
            "\nBIO ALIGNMENT AUDIT: PASSED"
        )


if __name__ == "__main__":
    main()
