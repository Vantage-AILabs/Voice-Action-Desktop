
import json
import re
from copy import deepcopy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

TEMPLATE_PATH = ROOT / "configs/nlu/desktop_record_example.json"
OUTPUT_PATH = ROOT / "tests/data/desktop_nlu_seed.jsonl"

# Hand-authored synthetic examples for NLU contract testing only.
CASES = [
    {
        "text": "Open Chrome",
        "intent": "OPEN_APP",
        "slots": {"APP": "Chrome"},
        "args": {"app_id": "app_chrome"},
        "critical": ["Open"],
    },
    {
        "text": "Find notes.txt",
        "intent": "FIND_FILE",
        "slots": {"QUERY": "notes.txt"},
        "args": {"query": "notes.txt"},
        "critical": ["Find"],
    },
    {
        "text": "Create folder Exams in Projects",
        "intent": "CREATE_FOLDER",
        "slots": {
            "NEW_NAME": "Exams",
            "DESTINATION": "Projects",
        },
        "args": {
            "new_name": "Exams",
            "destination_id": "folder_06",
        },
        "critical": ["Create"],
    },
    {
        "text": "Copy notes.txt to Archive",
        "intent": "COPY_FILE",
        "slots": {
            "SOURCE": "notes.txt",
            "DESTINATION": "Archive",
        },
        "args": {
            "source_id": "file_21",
            "destination_id": "folder_04",
        },
        "critical": ["Copy"],
    },
    {
        "text": "Move draft.txt to Archive",
        "intent": "MOVE_FILE",
        "slots": {
            "SOURCE": "draft.txt",
            "DESTINATION": "Archive",
        },
        "args": {
            "source_id": "file_22",
            "destination_id": "folder_04",
        },
        "critical": ["Move"],
    },
    {
        "text": "Rename draft.txt to final.txt",
        "intent": "RENAME_FILE",
        "slots": {
            "SOURCE": "draft.txt",
            "NEW_NAME": "final.txt",
        },
        "args": {
            "source_id": "file_22",
            "new_name": "final.txt",
        },
        "critical": ["Rename"],
    },
    {
        "text": "Do not move notes.txt",
        "intent": "NO_ACTION",
        "slots": {"SOURCE": "notes.txt"},
        "args": {},
        "critical": ["not", "move"],
    },
    {
        "text": "What's the weather today?",
        "intent": "OOS",
        "slots": {},
        "args": {},
        "critical": [],
    },
    {
        "text": "Copy notes.txt",
        "intent": "COPY_FILE",
        "slots": {"SOURCE": "notes.txt"},
        "args": {"source_id": "file_21"},
        "missing": ["DESTINATION"],
        "critical": ["Copy"],
    },
    {
        "text": "Move report.pdf to Archive",
        "intent": "MOVE_FILE",
        "slots": {
            "SOURCE": "report.pdf",
            "DESTINATION": "Archive",
        },
        "args": {"destination_id": "folder_04"},
        "relevant_ids": ["file_12", "file_31"],
        "critical": ["Move"],
    },
]


def find_span(text, value, span_type):
    # Require exactly one match to avoid silently wrong offsets.
    matches = list(re.finditer(re.escape(value), text))
    if len(matches) != 1:
        raise ValueError(f"Non-unique span: {value!r} in {text!r}")

    match = matches[0]
    return {
        "slot_type": span_type,
        "start": match.start(),
        "end": match.end(),
        "value": value,
    }


def build_records():
    with TEMPLATE_PATH.open("r", encoding="utf-8") as file:
        template = json.load(file)

    records = []

    for index, case in enumerate(CASES, start=1):
        record = deepcopy(template)
        text = case["text"]

        record["record_id"] = f"desktop-seed-{index:04d}-ref"
        record["request_id"] = f"desktop-seed-{index:04d}"
        record["family_id"] = "seed-fixture-workspace-01"
        record["partition"] = None
        record["text_source"] = "reference"
        record["reference_text"] = text
        record["text"] = text
        record["observed_asr_text"] = None
        record["label_status"] = "draft"

        record["text_label"] = {
            "intent": case["intent"],
            "slots": [
                find_span(text, value, slot_type)
                for slot_type, value in case["slots"].items()
            ],
            "missing_fields": case.get("missing", []),
        }

        arguments = {
            "app_id": None,
            "source_id": None,
            "destination_id": None,
            "new_name": None,
            "query": None,
        }
        arguments.update(case["args"])

        record["original_goal"] = {
            "intent": case["intent"],
            "arguments": arguments,
        }

        record["critical_spans"] = []
        for word in case["critical"]:
            pattern = rf"\b{re.escape(word)}\b"
            matches = list(re.finditer(pattern, text, re.IGNORECASE))

            if len(matches) != 1:
                raise ValueError(f"Invalid critical span: {word}")

            match = matches[0]
            record["critical_spans"].append({
                "type": "NEGATION" if word == "not" else "ACTION",
                "start": match.start(),
                "end": match.end(),
                "value": text[match.start():match.end()],
            })

        record["offline_scoring"] = {
            "relevant_ids": case.get("relevant_ids", []),
            "allowed_clarifications": [],
        }

        records.append(record)

    return records


def main():
    records = build_records()
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT_PATH.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"Created {len(records)} NLU fixture records")
    print(f"Saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
