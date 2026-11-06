
import json
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

from transformers import AutoTokenizer

from scripts.audit_slurp_bio_alignment import (
    trim_token_whitespace,
)


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

REVIEW_PATH = (
    ROOT
    / "data/reports/slurp_bio_alignment_review.jsonl"
)

MODEL_ID = "microsoft/deberta-v3-base"


# ============================================================
# HELPERS
# ============================================================

def without_whitespace(text):
    return "".join(
        character
        for character in text
        if not character.isspace()
    )


def print_differences(expected, actual):
    matcher = SequenceMatcher(
        None,
        expected,
        actual,
        autojunk=False,
    )

    for operation, a1, a2, b1, b2 in matcher.get_opcodes():
        if operation == "equal":
            continue

        print(
            f"  {operation}: "
            f"gold={expected[a1:a2]!r}, "
            f"covered={actual[b1:b2]!r}"
        )


# ============================================================
# INSPECT ONE PROBLEMATIC RECORD
# ============================================================

def inspect_record(record, tokenizer):
    text = record["text"]
    slots = record["slots"]

    encoding = tokenizer(
        text,
        add_special_tokens=True,
        return_offsets_mapping=True,
        truncation=False,
        padding=False,
    )

    offsets = encoding["offset_mapping"]
    token_strings = encoding.tokens()

    recorded_offsets = [
        tuple(pair)
        for pair in record["offset_mapping"]
    ]

    print("\n" + "=" * 65)
    print("PROBLEMATIC SLURP RECORD")
    print("=" * 65)

    print("SLURP ID:", record["slurp_id"])
    print("Split:", record["split"])
    print("Model:", record["model"])
    print("Issues:", record["issues"])
    print("Text:", repr(text))

    print(
        "Tokenizer offsets unchanged:",
        offsets == recorded_offsets,
    )

    # --------------------------------------------------------
    # SHOW ALL TOKEN OFFSETS
    # --------------------------------------------------------

    print("\nTOKEN DETAILS")
    print("-" * 65)

    effective_offsets = []

    for index, (start, end) in enumerate(offsets):
        if start == end:
            effective_start = start
            effective_end = end
        else:
            effective_start, effective_end = (
                trim_token_whitespace(
                    text, start, end
                )
            )

        effective_offsets.append(
            (effective_start, effective_end)
        )

        fragment = text[
            effective_start:effective_end
        ]

        print(
            f"{index:02d} "
            f"token={token_strings[index]!r} "
            f"raw=({start}, {end}) "
            f"effective=({effective_start}, {effective_end}) "
            f"text={fragment!r}"
        )

    # --------------------------------------------------------
    # INSPECT EACH GOLD ENTITY
    # --------------------------------------------------------

    for slot_number, slot in enumerate(slots, 1):
        slot_start = slot["start"]
        slot_end = slot["end"]

        gold_text = text[slot_start:slot_end]

        print("\n" + "-" * 65)
        print(f"ENTITY {slot_number}")
        print("-" * 65)

        print("Type:", slot["slot_type"])
        print("Gold offsets:", slot_start, slot_end)
        print("Gold value:", repr(slot["value"]))
        print("Text at offsets:", repr(gold_text))

        accepted_tokens = []
        crossing_tokens = []

        coverage = Counter()

        for token_index, (start, end) in enumerate(
            effective_offsets
        ):
            if start >= end:
                continue

            # No overlap with the entity.
            if end <= slot_start or start >= slot_end:
                continue

            # Token entirely inside the entity.
            if start >= slot_start and end <= slot_end:
                accepted_tokens.append((
                    token_index, start, end
                ))

                for position in range(start, end):
                    if not text[position].isspace():
                        coverage[position] += 1

            else:
                crossing_tokens.append((
                    token_index, start, end
                ))

        print("\nAccepted tokens:")

        for index, start, end in accepted_tokens:
            print(
                f"  #{index}: "
                f"{token_strings[index]!r} "
                f"({start}, {end}) "
                f"{text[start:end]!r}"
            )

        print("\nBoundary-crossing tokens:")

        for index, start, end in crossing_tokens:
            print(
                f"  #{index}: "
                f"{token_strings[index]!r} "
                f"({start}, {end}) "
                f"{text[start:end]!r}"
            )

        covered_text = "".join(
            text[start:end]
            for _, start, end in accepted_tokens
        )

        normalized_gold = without_whitespace(
            gold_text
        )

        normalized_covered = without_whitespace(
            covered_text
        )

        print("\nGold normalized:", repr(normalized_gold))
        print(
            "Covered normalized:",
            repr(normalized_covered),
        )

        print(
            "Coverage matches:",
            normalized_gold == normalized_covered,
        )

        # Identify characters that no accepted token covers.
        missing_positions = [
            position
            for position in range(slot_start, slot_end)
            if (
                not text[position].isspace()
                and coverage[position] == 0
            )
        ]

        # Identify characters covered more than once.
        duplicate_positions = [
            position
            for position in range(slot_start, slot_end)
            if coverage[position] > 1
        ]

        print("\nMissing character positions:")

        print([
            (position, text[position])
            for position in missing_positions
        ])

        print("\nDuplicate character positions:")

        print([
            (position, text[position], coverage[position])
            for position in duplicate_positions
        ])

        if normalized_gold != normalized_covered:
            print("\nExact differences:")
            print_differences(
                normalized_gold,
                normalized_covered,
            )


# ============================================================
# MAIN
# ============================================================

def main():
    if not REVIEW_PATH.exists():
        raise FileNotFoundError(REVIEW_PATH)

    with REVIEW_PATH.open(encoding="utf-8") as file:
        records = [
            json.loads(line)
            for line in file
            if line.strip()
        ]

    deberta_records = [
        record
        for record in records
        if record["model"] == "deberta"
    ]

    print(
        "Unresolved DeBERTa records:",
        len(deberta_records),
    )

    if not deberta_records:
        print("No unresolved DeBERTa records.")
        return

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID,
        use_fast=True,
    )

    if not tokenizer.is_fast:
        raise RuntimeError(
            "Fast tokenizer is required."
        )

    for record in deberta_records:
        inspect_record(record, tokenizer)

    print(
        "\nLAST DEBERTA ISSUE INSPECTION: COMPLETED"
    )


if __name__ == "__main__":
    main()
