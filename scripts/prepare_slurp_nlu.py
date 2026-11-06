
import json
import re
from collections import Counter
from pathlib import Path


# ============================================================
# PATHS AND CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

SOURCE = ROOT / "data/external/slurp"
OUTPUT = ROOT / "data/processed/slurp"
LABEL_PATH = ROOT / "configs/nlu/slurp_labels.json"

REVIEW_PATH = (
    ROOT / "data/reports/slurp_alignment_review.jsonl"
)
REPORT_PATH = (
    ROOT / "data/reports/slurp_conversion_report.json"
)

SPLITS = ("train", "devel", "test")

TAG = re.compile(
    r"\[(?P<type>[^:\[\]]+?)\s*:\s*"
    r"(?P<value>[^\[\]]+?)\]"
)

# Fixed review list from our SLURP source audit.
# These records remain in the original dataset.
# They are quarantined from this training export only.
EXPECTED_QUARANTINE_IDS = {
    340, 836, 1570, 1957, 2683, 3048, 3058,
    3366, 3608, 3638, 3652, 3683, 3824,
    3980, 4566, 5815, 5970, 6570, 6728,
    6733, 7171, 7268, 7353, 10148, 10304,
    10414, 10442, 11431, 11432, 11542,
    12007, 12540, 12607, 12908, 12915,
    13571, 13802, 13875, 14055, 14126,
    14127, 14297, 14405, 15350, 15404,
    15419, 15422, 15440, 15442, 15444,
    15593, 15594, 15615, 15667, 15668,
    16115, 16623,
}

EXPECTED_QUARANTINE_BY_SPLIT = {
    "train": 43,
    "devel": 3,
    "test": 11,
}


# ============================================================
# SOURCE READING
# ============================================================

def read_jsonl(path):
    records = []

    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, 1):
            if not line.strip():
                continue

            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON in {path}, "
                    f"line {line_number}"
                ) from exc

    return records


# ============================================================
# PRIMARY ALIGNMENT: SENTENCE ANNOTATION
# ============================================================

def parse_annotation(sentence, annotation):
    """
    Extract character-level spans from SLURP markup.

    Accept:
      - exact sentence matches
      - capitalization-only differences

    Reject:
      - different spelling
      - changed spacing
      - inserted/deleted characters

    All returned values come from the original sentence.
    """

    if not isinstance(sentence, str):
        raise ValueError("Invalid sentence.")

    if not isinstance(annotation, str):
        raise ValueError("Invalid annotation.")

    pieces = []
    slots = []
    cursor = 0
    output_length = 0

    for match in TAG.finditer(annotation):
        literal = annotation[cursor:match.start()]

        if "[" in literal or "]" in literal:
            raise ValueError(
                "Unrecognized annotation markup."
            )

        pieces.append(literal)
        output_length += len(literal)

        slot_type = match.group("type").strip()
        value = match.group("value")

        if not slot_type or not value.strip():
            raise ValueError(
                "Empty entity annotation."
            )

        start = output_length
        end = start + len(value)

        slots.append({
            "slot_type": slot_type,
            "start": start,
            "end": end,
            "value": value,
        })

        pieces.append(value)
        output_length = end
        cursor = match.end()

    tail = annotation[cursor:]

    if "[" in tail or "]" in tail:
        raise ValueError(
            "Unrecognized annotation markup."
        )

    pieces.append(tail)
    reconstructed = "".join(pieces)

    if reconstructed != sentence:
        if len(reconstructed) != len(sentence):
            raise ValueError(
                "Annotation requires token-level alignment."
            )

        same_except_case = all(
            original.casefold() == annotated.casefold()
            for original, annotated in zip(
                sentence, reconstructed
            )
        )

        if not same_except_case:
            raise ValueError(
                "Annotation requires token-level alignment."
            )

    for slot in slots:
        start = slot["start"]
        end = slot["end"]

        if not 0 <= start < end <= len(sentence):
            raise ValueError(
                "Invalid annotation character offsets."
            )

        slot["value"] = sentence[start:end]

        if not slot["value"].strip():
            raise ValueError(
                "Empty source entity value."
            )

    return slots


# ============================================================
# SECONDARY ALIGNMENT: SOURCE TOKEN IDS
# ============================================================

def normalize_without_spaces(text):
    return "".join(
        character.casefold()
        for character in text
        if not character.isspace()
    )


def normalized_sentence_positions(sentence):
    characters = []
    positions = []

    for index, character in enumerate(sentence):
        if character.isspace():
            continue

        for item in character.casefold():
            characters.append(item)
            positions.append(index)

    return "".join(characters), positions


def align_entities_from_tokens(record):
    """
    Recover spans using the original tokens and entity IDs.

    Only accept this fallback if the COMPLETE source-token
    sequence agrees with the COMPLETE sentence after
    removing whitespace and ignoring letter case.
    """

    sentence = record["sentence"]
    tokens = record["tokens"]
    entities = record["entities"]

    if not isinstance(tokens, list) or not tokens:
        raise ValueError("Missing source tokens.")

    normalized_sentence, character_positions = (
        normalized_sentence_positions(sentence)
    )

    token_parts = []
    seen_token_ids = set()

    for token in tokens:
        token_id = token["id"]
        surface = token["surface"]

        if type(token_id) is not int:
            raise ValueError("Invalid token ID.")

        if token_id in seen_token_ids:
            raise ValueError("Duplicate token ID.")

        if not isinstance(surface, str):
            raise ValueError("Invalid token surface.")

        normalized_surface = normalize_without_spaces(
            surface
        )

        if not normalized_surface:
            raise ValueError("Empty token surface.")

        seen_token_ids.add(token_id)
        token_parts.append(normalized_surface)

    if "".join(token_parts) != normalized_sentence:
        raise ValueError(
            "Token surfaces do not align with sentence."
        )

    token_positions = {}
    token_order = {}
    normalized_cursor = 0

    for order, (token, part) in enumerate(
        zip(tokens, token_parts)
    ):
        token_id = token["id"]

        first = normalized_cursor
        last = first + len(part)

        start = character_positions[first]
        end = character_positions[last - 1] + 1

        if not 0 <= start < end <= len(sentence):
            raise ValueError(
                "Invalid token character offsets."
            )

        token_positions[token_id] = (start, end)
        token_order[token_id] = order
        normalized_cursor = last

    slots = []

    for entity in entities:
        slot_type = entity["type"]
        entity_ids = entity["span"]

        if (
            not isinstance(entity_ids, list)
            or not entity_ids
            or any(
                type(token_id) is not int
                for token_id in entity_ids
            )
        ):
            raise ValueError(
                "Invalid entity token IDs."
            )

        if any(
            token_id not in token_positions
            for token_id in entity_ids
        ):
            raise ValueError(
                "Entity references missing token ID."
            )

        orders = [
            token_order[token_id]
            for token_id in entity_ids
        ]

        expected = list(
            range(orders[0], orders[0] + len(orders))
        )

        if orders != expected:
            raise ValueError(
                "Non-consecutive entity token span."
            )

        start = token_positions[entity_ids[0]][0]
        end = token_positions[entity_ids[-1]][1]

        value = sentence[start:end]

        if not value.strip():
            raise ValueError(
                "Empty aligned entity value."
            )

        slots.append({
            "slot_type": slot_type,
            "start": start,
            "end": end,
            "value": value,
        })

    slots.sort(
        key=lambda slot: (
            slot["start"], slot["end"]
        )
    )

    for previous, current in zip(
        slots, slots[1:]
    ):
        if current["start"] < previous["end"]:
            raise ValueError(
                "Overlapping entity spans."
            )

    return slots


# ============================================================
# LABEL CONFIGURATION
# ============================================================

def make_label_config(train_records):
    intents = sorted({
        f"{record['scenario']}_{record['action']}"
        for record in train_records
    })

    entity_types = sorted({
        entity["type"]
        for record in train_records
        for entity in record["entities"]
    })

    slot_tags = ["O"]

    for entity_type in entity_types:
        slot_tags.extend([
            f"B-{entity_type}",
            f"I-{entity_type}",
        ])

    return {
        "schema_version": "0.1",
        "task": "slurp_nlu",
        "intents": intents,
        "entity_types": entity_types,
        "slot_tags": slot_tags,
    }


# ============================================================
# SINGLE RECORD CONVERSION
# ============================================================

def convert_record(record, split, config):
    sentence = record["sentence"]

    scenario = record["scenario"]
    action = record["action"]
    intent = f"{scenario}_{action}"

    if intent not in config["intents"]:
        raise ValueError(
            f"Unknown SLURP intent: {intent}"
        )

    try:
        slots = parse_annotation(
            sentence,
            record["sentence_annotation"],
        )
        alignment_method = "sentence_annotation"

    except ValueError as exc:
        if str(exc) != (
            "Annotation requires token-level alignment."
        ):
            raise

        slots = align_entities_from_tokens(record)
        alignment_method = "source_token_fallback"

    source_counts = Counter(
        entity["type"]
        for entity in record["entities"]
    )

    converted_counts = Counter(
        slot["slot_type"]
        for slot in slots
    )

    if source_counts != converted_counts:
        raise ValueError(
            "Entity type/count mismatch."
        )

    for slot in slots:
        if slot["slot_type"] not in config["entity_types"]:
            raise ValueError(
                "Unknown entity type."
            )

        start = slot["start"]
        end = slot["end"]

        if sentence[start:end] != slot["value"]:
            raise ValueError(
                "Incorrect character offset."
            )

    slots.sort(
        key=lambda slot: (
            slot["start"], slot["end"]
        )
    )

    for previous, current in zip(
        slots, slots[1:]
    ):
        if current["start"] < previous["end"]:
            raise ValueError(
                "Overlapping source entities."
            )

    slurp_id = record["slurp_id"]

    return {
        "schema_version": "0.1",
        "dataset": "SLURP",
        "record_id": f"slurp-{slurp_id}",
        "family_id": f"slurp-{slurp_id}",
        "partition": split,
        "text_source": "reference",
        "reference_text": sentence,
        "text": sentence,
        "label_status": "source_gold",
        "text_label": {
            "intent": intent,
            "slots": slots,
            "missing_fields": [],
        },
        "provenance": {
            "source": "pswietojanski/slurp",
            "slurp_id": slurp_id,
            "source_split": split,
            "source_intent_field": record.get("intent"),
            "source_scenario": scenario,
            "source_action": action,
            "alignment_method": alignment_method,
        },
    }


# ============================================================
# JSONL WRITING
# ============================================================

def write_jsonl(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(
                json.dumps(
                    record,
                    ensure_ascii=False
                ) + "\n"
            )


# ============================================================
# DATASET CONVERSION WITH EXPLICIT QUARANTINE
# ============================================================

def main():
    sources = {
        split: read_jsonl(
            SOURCE / f"{split}.jsonl"
        )
        for split in SPLITS
    }

    config = make_label_config(
        sources["train"]
    )

    print(
        "Intent labels:",
        len(config["intents"])
    )
    print(
        "Entity types:",
        len(config["entity_types"])
    )
    print(
        "BIO tags:",
        len(config["slot_tags"])
    )

    if (
        len(config["intents"]) != 60
        or len(config["entity_types"]) != 55
        or len(config["slot_tags"]) != 111
    ):
        raise ValueError(
            "Unexpected SLURP label profile."
        )

    accepted = {split: [] for split in SPLITS}
    quarantine = []

    seen_ids = set()
    unexpected_errors = []

    for split in SPLITS:
        for record in sources[split]:
            record_id = record["slurp_id"]

            if record_id in seen_ids:
                unexpected_errors.append((
                    split,
                    record_id,
                    "Duplicate SLURP ID"
                ))
                continue

            seen_ids.add(record_id)

            try:
                converted = convert_record(
                    record, split, config
                )
                accepted[split].append(converted)

            except (
                ValueError,
                KeyError,
                TypeError,
                IndexError,
            ) as exc:
                reason = str(exc)

                quarantine.append({
                    "split": split,
                    "slurp_id": record_id,
                    "reason": reason,
                    "sentence": record.get("sentence"),
                    "sentence_annotation": record.get(
                        "sentence_annotation"
                    ),
                    "tokens": record.get("tokens"),
                    "entities": record.get("entities"),
                    "original_record": record,
                })

                if (
                    record_id
                    not in EXPECTED_QUARANTINE_IDS
                ):
                    unexpected_errors.append((
                        split, record_id, reason
                    ))

    actual_quarantine_ids = {
        record["slurp_id"]
        for record in quarantine
    }

    quarantine_counts = Counter(
        record["split"]
        for record in quarantine
    )

    if (
        unexpected_errors
        or actual_quarantine_ids
        != EXPECTED_QUARANTINE_IDS
        or dict(quarantine_counts)
        != EXPECTED_QUARANTINE_BY_SPLIT
    ):
        print("\nQUARANTINE VALIDATION FAILED")

        print("Unexpected errors:")
        for error in unexpected_errors[:20]:
            print(error)

        print(
            "Unexpected quarantined IDs:",
            sorted(
                actual_quarantine_ids
                - EXPECTED_QUARANTINE_IDS
            )
        )

        print(
            "Expected but not quarantined IDs:",
            sorted(
                EXPECTED_QUARANTINE_IDS
                - actual_quarantine_ids
            )
        )

        print(
            "Actual split counts:",
            dict(quarantine_counts)
        )

        raise RuntimeError(
            "Source data changed or unexpected "
            "conversion failures occurred."
        )

    # Every input must be accounted for.
    for split in SPLITS:
        source_count = len(sources[split])
        accepted_count = len(accepted[split])
        quarantined_count = quarantine_counts[split]

        if (
            accepted_count + quarantined_count
            != source_count
        ):
            raise RuntimeError(
                f"Record accounting failed for {split}."
            )

    # Only write results after passing all checks.
    OUTPUT.mkdir(parents=True, exist_ok=True)
    LABEL_PATH.parent.mkdir(
        parents=True, exist_ok=True
    )

    LABEL_PATH.write_text(
        json.dumps(
            config, indent=2, ensure_ascii=False
        ),
        encoding="utf-8",
    )

    for split in SPLITS:
        write_jsonl(
            OUTPUT / f"{split}.jsonl",
            accepted[split],
        )

    write_jsonl(REVIEW_PATH, quarantine)

    report = {
        "schema_version": "0.1",
        "dataset": "SLURP",
        "quarantine_policy": (
            "explicit_fixed_audit_review"
        ),
        "label_profile": {
            "intents": len(config["intents"]),
            "entity_types": len(config["entity_types"]),
            "bio_tags": len(config["slot_tags"]),
        },
        "splits": {},
        "total_source": 0,
        "total_accepted": 0,
        "total_quarantined": 0,
    }

    print("\nCONVERSION SUMMARY")

    for split in SPLITS:
        source_count = len(sources[split])
        accepted_count = len(accepted[split])
        quarantined_count = quarantine_counts[split]

        methods = Counter(
            record["provenance"]["alignment_method"]
            for record in accepted[split]
        )

        report["splits"][split] = {
            "source": source_count,
            "accepted": accepted_count,
            "quarantined": quarantined_count,
            "alignment_methods": dict(methods),
        }

        report["total_source"] += source_count
        report["total_accepted"] += accepted_count
        report["total_quarantined"] += quarantined_count

        print(f"\nSPLIT: {split}")
        print("Original:", source_count)
        print("Accepted:", accepted_count)
        print("Quarantined:", quarantined_count)
        print(
            "Annotation alignment:",
            methods["sentence_annotation"]
        )
        print(
            "Token fallback:",
            methods["source_token_fallback"]
        )

    REPORT_PATH.parent.mkdir(
        parents=True, exist_ok=True
    )

    REPORT_PATH.write_text(
        json.dumps(
            report, indent=2, ensure_ascii=False
        ),
        encoding="utf-8",
    )

    print("\nTOTAL SOURCE:", report["total_source"])
    print("TOTAL ACCEPTED:", report["total_accepted"])
    print(
        "TOTAL QUARANTINED:",
        report["total_quarantined"]
    )

    print("\nReview file:", REVIEW_PATH)
    print("Report file:", REPORT_PATH)

    print("\nSLURP CONVERSION WITH QUARANTINE: PASSED")


if __name__ == "__main__":
    main()
