
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data/external/slurp"

splits = ["train", "devel", "test"]
split_ids = {}

for split in splits:
    path = DATA_DIR / f"{split}.jsonl"

    if not path.exists():
        raise FileNotFoundError(path)

    records = []

    with path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON in {split}, line {line_no}"
                ) from exc

    if not records:
        raise ValueError(f"Empty split: {split}")

    required = {
        "slurp_id", "sentence", "scenario",
        "action", "entities", "tokens"
    }

    for record in records:
        if not required.issubset(record):
            raise ValueError(
                f"Missing fields in {split}: "
                f"{required - set(record)}"
            )

    intent_counts = Counter(
        f"{r['scenario']}_{r['action']}"
        for r in records
    )

    entity_types = {
        entity["type"]
        for record in records
        for entity in record["entities"]
    }

    split_ids[split] = {
        r["slurp_id"] for r in records
    }

    print(f"\nSPLIT: {split}")
    print("Records:", len(records))
    print("Unique intent labels:", len(intent_counts))
    print("Unique entity types:", len(entity_types))

    if split == "train":
        print("Example:", records[0]["sentence"])
        print("Fields:", sorted(records[0]))

for i, left in enumerate(splits):
    for right in splits[i + 1:]:
        overlap = split_ids[left] & split_ids[right]
        print(
            f"ID overlap {left}/{right}:",
            len(overlap)
        )

print("\nSLURP SOURCE INSPECTION: COMPLETED")
