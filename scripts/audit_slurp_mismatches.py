
from collections import Counter
from difflib import SequenceMatcher

from scripts.prepare_slurp_nlu import (
    SOURCE,
    SPLITS,
    TAG,
    read_jsonl,
)


def show_difference(expected, actual):
    matcher = SequenceMatcher(None, expected, actual)

    for operation, i1, i2, j1, j2 in matcher.get_opcodes():
        if operation != "equal":
            print(
                f"  {operation}: "
                f"sentence={expected[i1:i2]!r}, "
                f"reconstructed={actual[j1:j2]!r}"
            )


def main():
    for split in SPLITS:
        records = read_jsonl(SOURCE / f"{split}.jsonl")

        counts = Counter()
        shown = Counter()

        print(f"\n{'=' * 60}")
        print(f"SPLIT: {split}")

        for record in records:
            intent = (
                f"{record['scenario']}_{record['action']}"
            )

            original_intent = record["intent"]

            annotation = record["sentence_annotation"]
            reconstructed = TAG.sub(
                lambda match: match.group("value"),
                annotation,
            )

            sentence = record["sentence"]

            if original_intent != intent:
                counts["intent_mismatch"] += 1

                if shown["intent_mismatch"] < 3:
                    print("\nINTENT MISMATCH")
                    print("ID:", record["slurp_id"])
                    print("Original:", repr(original_intent))
                    print("Combined:", repr(intent))
                    print("Sentence:", repr(sentence))
                    shown["intent_mismatch"] += 1

            if reconstructed != sentence:
                counts["annotation_mismatch"] += 1

                if shown["annotation_mismatch"] < 5:
                    print("\nANNOTATION MISMATCH")
                    print("ID:", record["slurp_id"])
                    print("Sentence:", repr(sentence))
                    print("Annotation:", repr(annotation))
                    print("Reconstructed:", repr(reconstructed))
                    show_difference(sentence, reconstructed)
                    print(
                        "Entities:",
                        record["entities"],
                    )
                    shown["annotation_mismatch"] += 1

            if (
                original_intent != intent
                and reconstructed != sentence
            ):
                counts["both_mismatch"] += 1

        print("\nSUMMARY:", dict(counts))

    print("\nSLURP MISMATCH AUDIT: COMPLETED")


if __name__ == "__main__":
    main()
