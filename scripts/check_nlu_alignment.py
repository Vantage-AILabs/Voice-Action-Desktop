
import json
from pathlib import Path

from transformers import AutoTokenizer
from src.nlu.bio_alignment import align_bio_labels


ROOT = Path(__file__).resolve().parents[1]

LABEL_PATH = ROOT / "configs/nlu/desktop_labels.json"
DATA_PATH = ROOT / "tests/data/desktop_nlu_seed.jsonl"

MODELS = [
    "distilbert/distilbert-base-uncased",
    "microsoft/deberta-v3-base",
]


def main():
    labels = json.loads(LABEL_PATH.read_text(encoding="utf-8"))

    label2id = {
        name: index
        for index, name in enumerate(labels["slot_tags"])
    }
    id2label = {
        index: name
        for name, index in label2id.items()
    }

    with DATA_PATH.open(encoding="utf-8") as file:
        records = [
            json.loads(line)
            for line in file
            if line.strip()
        ]

    for model_name in MODELS:
        print(f"\nTesting tokenizer: {model_name}")

        tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            use_fast=True,
        )

        assert tokenizer.is_fast

        for record in records:
            result = align_bio_labels(
                text=record["text"],
                spans=record["text_label"]["slots"],
                tokenizer=tokenizer,
                label2id=label2id,
            )

            assert len(result["input_ids"]) == 128
            assert len(result["attention_mask"]) == 128
            assert len(result["slot_label_ids"]) == 128

            assert all(
                label == -100
                for label, mask in zip(
                    result["slot_label_ids"],
                    result["attention_mask"],
                )
                if mask == 0
            )

        # Display real tokens and BIO tags for one example.
        sample = next(
            record for record in records
            if record["text"] == "Copy notes.txt to Archive"
        )

        result = align_bio_labels(
            sample["text"],
            sample["text_label"]["slots"],
            tokenizer,
            label2id,
        )

        tokens = tokenizer.convert_ids_to_tokens(
            result["input_ids"]
        )

        print("\nToken -> BIO Label")

        for token, label_id, mask in zip(
            tokens,
            result["slot_label_ids"],
            result["attention_mask"],
        ):
            if mask == 0:
                break

            tag = (
                "IGNORED" if label_id == -100
                else id2label[label_id]
            )

            print(f"{token:20s} {tag}")

        print(f"\nPASS: {len(records)} records aligned")

    print("\nBIO ALIGNMENT: ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
