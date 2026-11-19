"""T36 targeted NO_ACTION/OOS hard-negative synthetic dataset, v1.

Generate auditable, disjoint *template-family* partitions without audio or
LLM self-labels. Do not train on the Calibration Lab 256/800 fixture texts.
The original T34 training JSONL is a separate, checksum-pinned dependency.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random

INTENTS = ("OPEN_APP", "FIND_FILE", "CREATE_FOLDER", "COPY_FILE", "MOVE_FILE",
           "RENAME_FILE", "NO_ACTION", "OOS")
SOURCE_SHA256 = "e8079e55bc074237028b569d3ab35611aee345dbbeaa14f298750d3092412468"
REGRESSION_SHA256 = "ba8c6559c3d9f6d7884ffed8d2fd11ae0067aff131e8b2c35dfa27375129325d"
PROVENANCE = "T36_TARGETED_HARDNEG_SYNTHETIC_V1"
APPS = ("Notepad", "Calculator", "Chrome", "Paint", "Spotify", "Teams",
        "Visual Studio Code", "Word", "Explorer", "Steam")
FILES = ("report.pdf", "notes.txt", "budget.xlsx", "lecture.docx", "outline.md")
FOLDERS = ("Archive", "Work", "Documents", "Projects", "Backups")
MEDIA = ("jazz", "rock", "classical", "lofi", "ambient", "blues")
PLACES = ("Istanbul", "Tokyo", "London", "Berlin", "Ankara", "Rome")
SUBJECTS = ("science", "history", "movies", "politics", "sports", "geography")

# Template families are intentionally disjoint across partitions. Replacing
# nouns DOES NOT make samples independent; all variants share one family ID.
FAMILIES = {
    "train": {
        "NO_ACTION": (
            "Please cancel the request to open {app}.",
            "Actually, never launch {app} for me.",
            "Hold on, don't copy {file} into {folder}.",
            "I changed my mind about opening {app}; forget that.",
            "Stop the pending move of {file}, please.",
            "Ignore the instruction about renaming {file}.",
            "Don't execute that file operation; leave {file} alone.",
            "Abort the planned folder creation in {folder}.",
            "No, I don't want {app} opened after all.",
            "Wait, cancel the action involving {file}.",
            "Please leave {file} where it is; don't move it.",
            "Forget my earlier request to start {app}.",
        ),
        "OOS": (
            "Can you recommend some {music} music?",
            "Tell me today's weather forecast for {place}.",
            "Please order dinner delivered to {place}.",
            "Play a playlist of {music} songs.",
            "What's the latest score in {subject}?",
            "Explain the basics of {subject} to me.",
            "Can you send a text message about {subject}?",
            "I need a reminder about {subject} tomorrow.",
            "Please tell me a joke about {subject}.",
            "Help me book a flight to {place}.",
            "Could you adjust the sound volume for {music}?",
            "What are the top headlines about {subject}?",
        ),
        "OPEN_APP": (
            "Open {app} on this PC.",
            "Please launch the application {app}.",
            "I want to start {app} now.",
            "Bring up {app} for me.",
        ),
    },
    "dev": {
        "NO_ACTION": (
            "Scratch that plan to run {app}, I withdraw it.",
            "You must not create the requested directory in {folder}.",
            "Undo my request, but do not touch {file}.",
            "I refuse the earlier instruction to move {file}.",
        ),
        "OOS": (
            "Could you put on some {music} radio?",
            "Find out tomorrow's temperature in {place}.",
            "Arrange a taxi for me in {place}.",
            "Give me advice on {subject}, please.",
        ),
        "OPEN_APP": (
            "Start up {app}, that's my intended command.",
            "Run the desktop program named {app}.",
        ),
    },
    "holdout": {
        "NO_ACTION": (
            "Please disregard the previous attempt to open {app}.",
            "I retract my instruction involving the document {file}.",
            "The proposed transfer of {file} is cancelled.",
            "That command to make a directory in {folder} is revoked.",
        ),
        "OOS": (
            "Would you queue {music} tracks on my speaker?",
            "Can you give me the climate outlook around {place}?",
            "I need a restaurant reservation in {place}.",
            "Tell me an interesting story about {subject}.",
        ),
        "OPEN_APP": (
            "Yes, I do want {app} to launch.",
            "Proceed with starting the installed {app} program.",
        ),
    },
}


def _jsonlines(rows):
    return "".join(json.dumps(r, ensure_ascii=False, sort_keys=True,
                              separators=(",", ":")) + "\n" for r in rows).encode("utf-8")


def sha256(path: Path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _read_existing(path: Path, *, expected_sha: str, expected_count: int):
    if sha256(path) != expected_sha:
        raise ValueError("Original T36 data SHA256 mismatch; never silently substitute a dataset")
    rows = []
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        record = json.loads(line)
        if record.get("text") != record.get("reference_text"):
            raise ValueError(f"Unexpected ASR/transcript in original row {number}")
        label = record.get("text_label") or {}
        if label.get("intent") not in INTENTS or not isinstance(label.get("slots"), list):
            raise ValueError(f"Invalid original NLU schema row {number}")
        rows.append(record)
    if len(rows) != expected_count:
        raise ValueError(f"Expected {expected_count} original records; got {len(rows)}")
    return rows


def _sample(template: str, intent: str, *, family_id: str, split: str, index: int, seed: int):
    rnd = random.Random(seed)
    values = {
        "app": rnd.choice(APPS),
        "file": rnd.choice(FILES),
        "folder": rnd.choice(FOLDERS),
        "music": rnd.choice(MEDIA),
        "place": rnd.choice(PLACES),
        "subject": rnd.choice(SUBJECTS),
    }
    # Surface-form variation stays inside its template family, so dev/holdout
    # cannot benefit from treating the same template with a new prefix as new.
    prefix = rnd.choice(("", "Hey, ", "Assistant, ", "Okay, ", "Listen, ", "Quick question: "))
    text = prefix + template.format(**values)
    spans = []
    if intent == "OPEN_APP":
        needle = values["app"]
        start = text.index(needle)
        spans = [{"slot_type": "APP", "start": start, "end": start + len(needle),
                  "value": needle}]
    return {
        "schema_version": "0.1",
        "dataset": "desktop_voice_to_action",
        "record_id": f"hardneg-{split}-{intent.lower()}-{family_id.split('-')[-1]}-{index:03d}",
        "family_id": family_id,
        "partition": split,
        "text_source": "synthetic_generated_text",
        "reference_text": text,
        "text": text,
        "label_status": "synthetic_gold",
        "text_label": {"intent": intent, "slots": spans, "missing_fields": []},
        "provenance": {
            "generator": PROVENANCE,
            "family_id": family_id, "split": split, "template": template,
            "seed": seed, "source_is_real_audio": False,
        },
    }


def generate(*, seed=36019, per_family_train=18,
             per_family_dev=12, per_family_holdout=12):
    counts = {"train": per_family_train, "dev": per_family_dev,
              "holdout": per_family_holdout}
    out = {key: [] for key in FAMILIES}
    for split, groups in FAMILIES.items():
        for intent, templates in groups.items():
            for family_index, template in enumerate(templates):
                family_id = f"t36hard-{split}-{intent.lower()}-template-{family_index:03d}"
                seen = set()
                for k in range(counts[split]):
                    # Stable per-family randomness; independent of file order.
                    local_seed = seed + (1000000 if split == "dev" else
                                  2000000 if split == "holdout" else 0) + (
                                  INTENTS.index(intent) * 100000
                                  + family_index * 4099 + k * 13)
                    row = _sample(template, intent, family_id=family_id,
                                  split=split, index=k, seed=local_seed)
                    if row["text"].casefold() in seen:
                        # Avoid nominally distinct records of the same text.
                        continue
                    seen.add(row["text"].casefold())
                    out[split].append(row)
    return out


def prepare(out: Path, train_source: Path, regression_source: Path, *,
            seed=36019):
    out = Path(out)
    if out.exists():
        raise FileExistsError("Never overwrite an experiment dataset directory")
    original = _read_existing(train_source, expected_sha=SOURCE_SHA256,
                              expected_count=6000)
    regression = _read_existing(regression_source, expected_sha=REGRESSION_SHA256,
                                expected_count=1000)
    parts = generate(seed=seed)
    by_text = {}
    for split, rows in [("original_fit", original), ("historical_regression", regression),
                        *parts.items()]:
        for row in rows:
            key = row["text"].strip().casefold()
            prior = by_text.get(key)
            if prior and prior != split:
                raise ValueError("Exact transcript leakage across fit/dev/holdout: " + key[:30])
            by_text[key] = split
    family_splits = defaultdict(set)
    for split, rows in parts.items():
        for row in rows:
            family_splits[row["family_id"]].add(split)
            assert row["text_label"]["intent"] in INTENTS
            for item in row["text_label"]["slots"]:
                assert row["text"][item["start"]:item["end"]] == item["value"]
    if any(len(v) != 1 for v in family_splits.values()):
        raise ValueError("Template family leakage across splits")
    # The original 6k is always retained; targeted synthetic examples are
    # additive. No inspected T27/T32/T33/T34 diagnostics or Balanced cases are
    # used for fitting or checkpoint selection.
    mixed_train = original + parts["train"]
    out.mkdir(parents=True, exist_ok=False)
    paths = {key: out / (key + ".jsonl") for key in ("mixed_train", "dev_hard", "holdout_hard")}
    paths["mixed_train"].write_bytes(_jsonlines(mixed_train))
    paths["dev_hard"].write_bytes(_jsonlines(parts["dev"]))
    paths["holdout_hard"].write_bytes(_jsonlines(parts["holdout"]))
    manifest = {
        "schema_version": PROVENANCE,
        "seed": seed,
        "source_t36_train_sha256": SOURCE_SHA256,
        "historical_regression_sha256": REGRESSION_SHA256,
        "data_counts": {
            "old_train": len(original), "new_train": len(parts["train"]),
            "mixed_train": len(mixed_train), "dev_hard": len(parts["dev"]),
            "holdout_hard": len(parts["holdout"])},
        "label_counts": {
            k: dict(Counter(r["text_label"]["intent"] for r in rows))
            for k, rows in [("mixed_train", mixed_train),
                            ("dev_hard", parts["dev"]), ("holdout_hard", parts["holdout"])]
        },
        "template_families": len(family_splits),
        "source_type": "synthetic_text_only",
        "real_audio_used": False,
        "training_not_started": True,
        "holdout_reserved_for_final_eval_only": True,
        "historical_dev_is_not_independent": True,
        "real_world_generalization_claimed": False,
        "selected_t36_weights_preserved": True,
        "sha256": {k: sha256(v) for k, v in paths.items()},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False,
                                      indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-source", type=Path, required=True)
    parser.add_argument("--regression-source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=36019)
    arg = parser.parse_args()
    print(json.dumps(prepare(arg.out, arg.train_source, arg.regression_source, seed=arg.seed),
                     indent=2))
