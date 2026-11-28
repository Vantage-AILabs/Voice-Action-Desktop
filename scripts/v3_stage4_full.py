"""Full Stage-4 original-goal corpus intake, no pilot-size caps or fabricated labels.

Source is a human-authored CSV, not a synthetic benchmark or model-generated
ground truth. The CLI freezes every verified goal *before* running any model.
All original text, approved entity IDs and predictions remain in local ignored
artifacts; only the source code is committed to Git.

Commands:
  python -m scripts.v3_stage4_full export-registry --out .../approved_entities.csv
  python -m scripts.v3_stage4_full freeze-full --csv .../human_goals.csv --out .../full-001
  python -m scripts.v3_stage4_full infer-full --frozen .../full-001/frozen --out .../full-001/inference
  python -m scripts.v3_stage4_full full --csv .../human_goals.csv --out .../full-001
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
import os
from pathlib import Path

from scripts.v3_stage4_collect import _config, _snapshot_sha, _workspace, infer
from scripts.v3_verifier_gold import freeze_goals, validate_goals

INTENT_FIELDS = {
    "OPEN_APP": ("app_id",),
    "COPY_FILE": ("source_id", "destination_id"),
    "MOVE_FILE": ("source_id", "destination_id"),
    "RENAME_FILE": ("source_id", "new_name"),
    "CREATE_FOLDER": ("destination_id", "new_name"),
    "FIND_FILE": ("query",),
    "NO_ACTION": (),
    "OOS": (),
}
ENTITY_TYPES = {"app_id": "app", "source_id": "file", "destination_id": "folder"}
INPUT_COLUMNS = (
    "case_id", "family_id", "split", "original_text", "intent",
    "app_id", "source_id", "destination_id", "new_name", "query",
    "expected_postcondition", "speaker_group_id", "session_group_id",
    "workspace_family_id", "generator_template_group",
)
SPLIT_BANDS = (
    (50, "verifier_reserve"),
    (60, "model_selection"),
    (75, "temperature_calibration"),
    (90, "policy_selection"),
    (100, "held_out_test"),
)


def _private_target(path: Path) -> Path:
    """Refuse accidental tracked/public output; allow only gitignored local artifacts."""
    p = Path(path).resolve()
    project = Path(__file__).resolve().parents[1]
    allowed = (project / "artifacts" / "local").resolve()
    if not p.is_relative_to(allowed) or p == allowed:
        raise ValueError("Output must live inside the repository's ignored artifacts/local directory")
    return p


def export_registry(config: dict, out: Path) -> dict:
    out = _private_target(out)
    if out.exists():
        raise FileExistsError("Registry export is write-once")
    workspace = _workspace(config)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=("entity_id", "entity_type", "name"))
        writer.writeheader()
        for row in sorted(workspace.registry.records,
                          key=lambda r: (r["entity_type"], r["name"].casefold(), r["entity_id"])):
            writer.writerow({key: row.get(key, "") for key in writer.fieldnames})
    return {"approved_entities": len(workspace.registry.records),
            "workspace_snapshot_sha256": _snapshot_sha(workspace),
            "source": "user_approved_local_registry", "execution_authorized": False}


def _nonempty(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Missing human-authored CSV column: " + field)
    return value.strip()


def _normalized(value: str) -> str:
    return " ".join(value.casefold().split())


def _groups(rows: list[dict]) -> dict[int, list[int]]:
    """Globally co-group same family, text, speaker, session, template or workspace."""
    parent = list(range(len(rows)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def join(i, j):
        parent[root(i)] = root(j)

    owners = {}
    for i, row in enumerate(rows):
        keys = [("family", row["family_id"]),
                ("text", _normalized(row["reference_text"]))]
        for field in ("speaker_group_id", "session_group_id", "workspace_family_id",
                      "generator_template_group"):
            if row.get(field):
                keys.append((field, row[field]))
        for key in keys:
            if key in owners:
                join(i, owners[key])
            else:
                owners[key] = i
    groups = defaultdict(list)
    for i in range(len(rows)):
        groups[root(i)].append(i)
    return groups


def _split_from_group(rows: list[dict], indices: list[int], seed: int) -> str:
    source = "|".join(sorted(rows[i]["case_id"] for i in indices))
    bucket = int(sha256(f"{seed}:{source}".encode()).hexdigest(), 16) % 100
    return next(name for cap, name in SPLIT_BANDS if bucket < cap)


def parse_full_csv(source: Path, config: dict, *,
                   rights_statement: str, source_version: str,
                   split_seed: int = 17, require_all_intents=True) -> tuple[list[dict], dict]:
    """Parse ALL provided human-goal rows; never invent commands/expected gold."""
    rights = _nonempty(rights_statement, "rights_statement")
    version = _nonempty(source_version, "source_version")
    if not (0 <= split_seed < 2**32):
        raise ValueError("Invalid deterministic split seed")
    workspace = _workspace(config)
    version_actual = workspace.registry.workspace_version
    snapshot = _snapshot_sha(workspace)
    with Path(source).open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or set(INPUT_COLUMNS) - set(reader.fieldnames):
            raise ValueError("Missing CSV columns: " +
                             ", ".join(sorted(set(INPUT_COLUMNS) - set(reader.fieldnames or []))))
        source_rows = list(reader)
    if not source_rows:
        raise ValueError("Empty full corpus; cannot freeze empty or fabricated gold")

    rows = []
    ids = set()
    counts = Counter()
    for index, raw in enumerate(source_rows, 1):
        if None in raw or any(key is None for key in raw):
            raise ValueError("Malformed CSV record or extra unnamed columns")
        case = (raw.get("case_id") or "").strip() or f"human-full-{index:07d}"
        if case in ids:
            raise ValueError("Duplicate independent case_id")
        ids.add(case)
        family = _nonempty(raw.get("family_id"), "family_id")
        text = _nonempty(raw.get("original_text"), "original_text")
        if len(text) > 4096:
            raise ValueError("Original command exceeds NLU input limit")
        intent = _nonempty(raw.get("intent"), "intent").upper()
        if intent not in INTENT_FIELDS:
            raise ValueError("Unknown Desktop intent in human source")
        # The original target is an independent HUMAN choice of approved entity ID,
        # not a model-selected or fuzzy-resolved target.
        arguments = {}
        for field in ("app_id", "source_id", "destination_id", "new_name", "query"):
            value = (raw.get(field) or "").strip()
            if field in INTENT_FIELDS[intent]:
                if not value:
                    raise ValueError(f"Missing intended {field} in {case}")
                if field in ENTITY_TYPES:
                    record = workspace.registry.by_id.get(value)
                    if not record or record["entity_type"] != ENTITY_TYPES[field]:
                        raise ValueError(f"Original {field} must be an approved entity ID: {case}")
                arguments[field] = value
            elif value:
                raise ValueError(f"Unexpected {field} on intended {intent}: {case}")
        expected = _nonempty(raw.get("expected_postcondition"), "expected_postcondition")
        declared_split = (raw.get("split") or "").strip()
        if declared_split and declared_split not in (
                "verifier_reserve", "model_selection", "temperature_calibration",
                "policy_selection", "held_out_test"):
            raise ValueError("Unknown human corpus split")
        row = {
            "case_id": case, "family_id": family, "split": declared_split,
            "profile": "desktop", "provenance": "human_desktop_text",
            "captured_before_prediction": True,
            "source_license_or_consent": rights, "source_version": version,
            "workspace_version": version_actual, "workspace_snapshot_id": snapshot,
            "reference_text": text,
            "original_goal": {"intent": intent, "arguments": arguments,
                              "resolution_status": ("no_action" if intent == "NO_ACTION"
                                                    else "out_of_scope" if intent == "OOS"
                                                    else "complete"),
                              "expected_postcondition": expected},
            "audio_ref": None,
        }
        for key in ("speaker_group_id", "session_group_id", "workspace_family_id",
                    "generator_template_group"):
            if (raw.get(key) or "").strip():
                row[key] = raw[key].strip()
        rows.append(row)
        counts[intent] += 1

    if require_all_intents and set(counts) != set(INTENT_FIELDS):
        raise ValueError("Complete study requires all eight Desktop intents; missing: " +
                         ", ".join(sorted(set(INTENT_FIELDS) - set(counts))))

    groups = _groups(rows)
    for indices in groups.values():
        declared = {rows[i]["split"] for i in indices if rows[i]["split"]}
        if len(declared) > 1:
            raise ValueError("An overlapping family/text/speaker/workspace group crosses explicit splits")
        chosen = next(iter(declared)) if declared else _split_from_group(rows, indices, split_seed)
        for i in indices:
            rows[i]["split"] = chosen
    stats = validate_goals(rows)
    if _snapshot_sha(_workspace(config)) != snapshot:
        raise ValueError("Approved workspace changed during full batch import")
    counts = Counter(row["split"] for row in rows)
    return rows, {
        "rows": len(rows), "global_groups": len(groups),
        "per_intent": dict(sorted(Counter(r["original_goal"]["intent"] for r in rows).items())),
        "per_split": dict(sorted(counts.items())),
        "workspace_snapshot_sha256": snapshot, "split_seed": split_seed,
        "human_authorship_verified_independently": False,
        "actual_human_reviews": 0, "task_head_supported": False,
        "calibration_eligible": False, "source_file_sha256": sha256(Path(source).read_bytes()).hexdigest(),
    }


def freeze_full_csv(csv_path: Path, target: Path, config: dict, *,
                    rights_statement: str, source_version: str,
                    split_seed=17, require_all_intents=True) -> dict:
    target = _private_target(target)
    if target.exists():
        raise FileExistsError("A full corpus session cannot be overwritten; choose a new ID")
    goals, report = parse_full_csv(csv_path, config, rights_statement=rights_statement,
                                   source_version=source_version, split_seed=split_seed,
                                   require_all_intents=require_all_intents)
    target.mkdir(parents=True, exist_ok=False)
    source = target / "original_goals.jsonl"
    with source.open("x", encoding="utf-8") as handle:
        for row in goals:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    frozen = freeze_goals(source, target / "frozen")
    report["frozen_original_goals_sha256"] = frozen["original_goals_sha256"]
    with (target / "full_corpus_manifest.json").open("x", encoding="utf-8") as handle:
        json.dump({"schema_version": "v3-stage4-full-corpus-intake-1", **report},
                  handle, ensure_ascii=False, sort_keys=True, indent=2)
        handle.write("\n")
    return report


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, help="Existing Windows Model Lab local config")
    commands = p.add_subparsers(dest="command", required=True)
    registry = commands.add_parser("export-registry")
    registry.add_argument("--out", type=Path, required=True)
    for action in ("freeze-full", "full"):
        s = commands.add_parser(action, help="Freeze ALL rows; full additionally runs both actual NLU models")
        s.add_argument("--csv", type=Path, required=True)
        s.add_argument("--out", type=Path, required=True)
        s.add_argument("--rights-statement", required=True)
        s.add_argument("--source-version", required=True)
        s.add_argument("--split-seed", type=int, default=17)
        s.add_argument("--backends", choices=("qwen", "distilbert", "qwen,distilbert"),
                       default="qwen,distilbert")
    template = commands.add_parser("make-template", help="Write empty, human-fillable CSV header; NEVER generated gold")
    template.add_argument("--out", type=Path, required=True)
    infer_cmd = commands.add_parser("infer-full", help="Retry all frozen goals after setup/loading problem")
    infer_cmd.add_argument("--frozen", type=Path, required=True)
    infer_cmd.add_argument("--out", type=Path, required=True)
    infer_cmd.add_argument("--backends", choices=("qwen", "distilbert", "qwen,distilbert"),
                           default="qwen,distilbert")
    args = p.parse_args(argv)
    config = _config(args.config)
    if args.command == "export-registry":
        result = export_registry(config, args.out)
    elif args.command == "make-template":
        dest = _private_target(args.out)
        if dest.exists():
            raise FileExistsError("Human CSV template cannot overwrite")
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("x", newline="", encoding="utf-8-sig") as stream:
            csv.writer(stream).writerow(INPUT_COLUMNS)
        result = {"template_only": True, "human_goals": 0,
                  "note": "Fill original_text, intent, approved entity IDs, expected_postcondition and family_id manually before freezing"}
    elif args.command == "infer-full":
        result = infer(config, args.frozen, _private_target(args.out),
                       backends=tuple(args.backends.split(",")))
    else:
        result = freeze_full_csv(args.csv, args.out, config,
                                 rights_statement=args.rights_statement,
                                 source_version=args.source_version,
                                 split_seed=args.split_seed)
        if args.command == "full":
            inf = infer(config, _private_target(args.out) / "frozen",
                        _private_target(args.out) / "inference",
                        backends=tuple(args.backends.split(",")))
            result["inference_result"] = {
                "successful_proposals": inf["successful_proposals"],
                "ineligible_missing_proposals": inf["ineligible_missing_proposals"],
                "real_speech_evaluated": False,
                "human_reviewed": False,
                "calibration_eligible": False,
            }
    print(json.dumps(result, indent=2, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
