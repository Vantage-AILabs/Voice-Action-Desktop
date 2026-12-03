"""Create paired semantic challenges from audited Desktop model_select rows."""
import argparse
import json
from pathlib import Path


def challenge_pairs(row):
    if row["split"] != "model_select" or row["kind"] != "positive":
        return
    intent = row["proposed_intent"]
    if intent not in {"COPY_FILE", "MOVE_FILE"}:
        return
    slots = row["proposed_slots"]
    indexed = {slot["slot_type"]: slot["value"] for slot in slots}
    if len(slots) != 2 or set(indexed) != {"SOURCE", "DESTINATION"}:
        return
    positive = {**row, "y_sem": 1, "y_task": None}
    other = "MOVE_FILE" if intent == "COPY_FILE" else "COPY_FILE"
    yield "copy_vs_move", positive, {**positive, "proposed_intent": other, "y_sem": 0}
    source, dest = indexed["SOURCE"], indexed["DESTINATION"]
    if " ".join(source.casefold().split()) != " ".join(dest.casefold().split()):
        swapped = [
            {**slot, "value": dest if slot["slot_type"] == "SOURCE" else source}
            for slot in slots
        ]
        yield "swapped_roles", positive, {**positive, "proposed_slots": swapped, "y_sem": 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pairs", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.pairs.open(encoding="utf-8") as source, args.output.open("x", encoding="utf-8") as target:
        for line in source:
            if line.strip():
                for kind, positive, negative in challenge_pairs(json.loads(line)):
                    target.write(json.dumps({"challenge": kind, "positive": positive,
                                             "negative": negative}, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
