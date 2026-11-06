
import json
from collections import Counter
from difflib import SequenceMatcher

from scripts.prepare_slurp_nlu import (
    REVIEW_PATH,
    TAG,
)


# How many detailed examples to display.
SHOW_EXAMPLES = 12


def normalize_with_positions(text):
    """
    Normalize case and whitespace for comparison.
    Keep the original character positions.
    """
    chars = []
    positions = []

    for index, character in enumerate(text):
        if character.isspace():
            continue

        for folded in character.casefold():
            chars.append(folded)
            positions.append(index)

    return "".join(chars), positions


def find_exact_candidates(sentence, phrase):
    """
    Search an entity phrase in the sentence after
    removing whitespace and case differences.

    Returns offsets in the original sentence.
    No fuzzy or approximate matching.
    """
    normalized_sentence, positions = (
        normalize_with_positions(sentence)
    )

    normalized_phrase, _ = (
        normalize_with_positions(phrase)
    )

    if not normalized_phrase:
        return []

    matches = []
    cursor = 0

    while True:
        index = normalized_sentence.find(
            normalized_phrase, cursor
        )

        if index == -1:
            break

        start = positions[index]
        end = positions[
            index + len(normalized_phrase) - 1
        ] + 1

        matches.append({
            "start": start,
            "end": end,
            "value": sentence[start:end],
        })

        cursor = index + 1

    return matches


def get_entity_phrases(record):
    tokens = record.get("tokens") or []
    entities = record.get("entities") or []

    token_lookup = {
        token["id"]: token["surface"]
        for token in tokens
    }

    results = []

    for entity in entities:
        token_ids = entity.get("span", [])

        surfaces = [
            token_lookup.get(token_id)
            for token_id in token_ids
        ]

        if any(surface is None for surface in surfaces):
            phrase = None
            candidates = []
        else:
            phrase = " ".join(surfaces)
            candidates = find_exact_candidates(
                record["sentence"],
                phrase,
            )

        results.append({
            "type": entity["type"],
            "token_ids": token_ids,
            "token_phrase": phrase,
            "candidates": candidates,
        })

    return results


def inspect_record(record):
    sentence = record["sentence"]
    annotation = record["sentence_annotation"]

    tokens = record.get("tokens") or []
    entities = record.get("entities") or []

    token_text = " ".join(
        token["surface"] for token in tokens
    )

    reconstructed_annotation = TAG.sub(
        lambda match: match.group("value"),
        annotation,
    )

    normalized_sentence, _ = (
        normalize_with_positions(sentence)
    )
    normalized_tokens, _ = (
        normalize_with_positions(token_text)
    )

    matcher = SequenceMatcher(
        None,
        normalized_sentence,
        normalized_tokens,
        autojunk=False,
    )

    differences = []

    for operation, a1, a2, b1, b2 in (
        matcher.get_opcodes()
    ):
        if operation == "equal":
            continue

        differences.append({
            "operation": operation,
            "sentence_part": normalized_sentence[a1:a2],
            "token_part": normalized_tokens[b1:b2],
        })

    entity_details = get_entity_phrases(record)

    if not entities:
        category = "no_entities"

    elif all(
        len(item["candidates"]) == 1
        for item in entity_details
    ):
        category = "unique_entity_phrase_matches"

    elif all(
        len(item["candidates"]) >= 1
        for item in entity_details
    ):
        category = "some_ambiguous_entity_matches"

    else:
        category = "missing_entity_phrase_matches"

    return {
        "category": category,
        "token_text": token_text,
        "annotation_reconstructed": reconstructed_annotation,
        "differences": differences,
        "entity_details": entity_details,
    }


def main():
    if not REVIEW_PATH.exists():
        raise FileNotFoundError(
            f"Review file not found: {REVIEW_PATH}"
        )

    with REVIEW_PATH.open(encoding="utf-8") as file:
        records = [
            json.loads(line)
            for line in file
            if line.strip()
        ]

    categories = Counter()
    split_counts = Counter()
    inspected = []

    for record in records:
        result = inspect_record(record)

        categories[result["category"]] += 1
        split_counts[record["split"]] += 1

        inspected.append((record, result))

    print("=" * 65)
    print("SLURP UNRESOLVED ALIGNMENT AUDIT")
    print("=" * 65)

    print("\nTotal unresolved records:", len(records))

    print("\nBY SPLIT")
    for split, count in sorted(split_counts.items()):
        print(f"{split}: {count}")

    print("\nBY CATEGORY")
    for category, count in categories.most_common():
        print(f"{category}: {count}")

    print("\n" + "=" * 65)
    print("DETAILED EXAMPLES")
    print("=" * 65)

    for record, result in inspected[:SHOW_EXAMPLES]:
        print("\n" + "-" * 65)

        print("Split:", record["split"])
        print("SLURP ID:", record["slurp_id"])
        print("Category:", result["category"])

        print("Sentence:")
        print(repr(record["sentence"]))

        print("Annotation:")
        print(repr(record["sentence_annotation"]))

        print("Reconstructed annotation:")
        print(repr(result["annotation_reconstructed"]))

        print("Combined token surfaces:")
        print(repr(result["token_text"]))

        print("Token/Sentence differences:")
        for difference in result["differences"][:5]:
            print(" ", difference)

        print("Entity candidates:")
        for entity in result["entity_details"]:
            print(" ", entity)

    print("\n" + "=" * 65)
    print("REMAINING IDS BY CATEGORY")
    print("=" * 65)

    for category in categories:
        ids = [
            record["slurp_id"]
            for record, result in inspected
            if result["category"] == category
        ]

        print(f"\n{category}:")
        print(ids)

    print("\nSLURP UNRESOLVED AUDIT: COMPLETED")


if __name__ == "__main__":
    main()
