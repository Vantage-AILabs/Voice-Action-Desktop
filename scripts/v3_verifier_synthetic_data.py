"""Produce full synthetic-only dual-head Verifier training rows, without manual CSV.

Inputs are the pre-existing SHA-locked 1,520 generated goals and 6,080
programmatic semantic pairs. Task proxy labels compare proposed actions with
programmatic goals in a strictly fictional registry, NOT real user success.
Never claim human original goals, real ASR, deployment calibration, or Windows
authorization. No actual NLU model or Verifier inference in this command.

    python -m scripts.v3_verifier_synthetic_data --out artifacts/local/v3/verifier/data-v1
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

from scripts.v3_synthetic_auto import SOURCE, source_audit, synthetic_registry
from scripts.v3_stage4_full import _private_target
from src.verifier.features import FEATURE_NAMES, FEATURE_SCHEMA_VERSION, pack_features

EXPECTED_SPLITS = ("verifier_fit", "verifier_reserve", "model_select",
                   "temperature_calibration", "policy_tuning", "final_test")
ROLE_FIELD = {"APP": ("app_id", "app"), "SOURCE": ("source_id", "file"),
              "DESTINATION": ("destination_id", "folder"),
              "NEW_NAME": ("new_name", None), "QUERY": ("query", None)}
REQUIRED = {
    "OPEN_APP": {"APP"}, "COPY_FILE": {"SOURCE", "DESTINATION"},
    "MOVE_FILE": {"SOURCE", "DESTINATION"},
    "RENAME_FILE": {"SOURCE", "NEW_NAME"},
    "CREATE_FOLDER": {"DESTINATION", "NEW_NAME"},
    "FIND_FILE": {"QUERY"}, "NO_ACTION": set(), "OOS": set(),
}
MUTATIONS = {"COPY_FILE", "MOVE_FILE", "RENAME_FILE", "CREATE_FOLDER"}


def _sha(data: bytes) -> str:
    return sha256(data).hexdigest()


def _slots(row):
    slots = row["candidate_slots"]
    if not isinstance(slots, list):
        return None
    roles = {}
    for slot in slots:
        if not isinstance(slot, dict):
            return None
        role, value = slot.get("slot_type"), slot.get("value")
        if role not in ROLE_FIELD or not isinstance(value, str) or not value.strip() or role in roles:
            return None
        roles[role] = value
    return roles


def _derive_candidate(pair, registry):
    """Only candidate text, slots and fictional registry; NEVER gold or label."""
    intent = pair["candidate_intent"]
    slots = _slots(pair)
    if intent not in REQUIRED or slots is None or set(slots) != REQUIRED[intent]:
        return None, {}, {}, "malformed_or_incomplete_candidate"
    arguments = {}
    features = {"is_mutation": float(intent in MUTATIONS)}
    candidates = []
    for role, value in slots.items():
        field, kind = ROLE_FIELD[role]
        if kind is None:
            arguments[field] = value
            continue
        ids = registry.exact_ids(value, kind)
        candidates.append(len(ids))
        arguments[field] = ids[0] if len(ids) == 1 else None
        if role == "SOURCE":
            features["source_exists"] = float(len(ids) == 1)
        elif role == "DESTINATION":
            features["destination_exists"] = float(len(ids) == 1)
    if candidates:
        features["entity_candidate_count"] = max(candidates)
        features["entity_top_score"] = float(all(n == 1 for n in candidates))
        features["entity_margin"] = float(all(n == 1 for n in candidates))
    if any(ROLE_FIELD[r][1] is not None and arguments[ROLE_FIELD[r][0]] is None
           for r in slots):
        return arguments, features, slots, "unresolved_fictional_entity"
    return arguments, features, slots, "synthetic_unique_exact"


def _task_proxy(pair, goal, registry, candidate):
    """Compare frozen programmatic goal to candidate outcome; unknown != failure.

    Known results mean *fictional goal/proposal agreement*, NOT independently
    observed OS postconditions. FIND_FILE requires actual search-result evidence,
    so a matching search is unknown rather than a task success.
    """
    arguments, features, slots, status = candidate
    expected = goal["offline_original_goal"]
    if status == "malformed_or_incomplete_candidate":
        return None, "incomplete_synthetic_candidate"
    intent = pair["candidate_intent"]
    if intent != expected["intent"]:
        return 0, "wrong_intent_against_programmatic_goal"
    if intent in {"NO_ACTION", "OOS"}:
        return 1, "correct_nonexecutable_disposition"
    if status != "synthetic_unique_exact":
        return None, "fictional_registry_unresolved"
    intended = {s["slot_type"]: s["value"] for s in expected["slots"]}
    if intent == "FIND_FILE":
        if slots.get("QUERY") != intended.get("QUERY"):
            return 0, "wrong_search_query"
        return None, "actual_search_results_not_available"
    if set(slots) != set(intended):
        return 0, "wrong_argument_roles"
    for role, reference in intended.items():
        field, kind = ROLE_FIELD[role]
        if kind is None:
            match = arguments[field] == reference
        else:
            ids = registry.exact_ids(reference, kind)
            match = len(ids) == 1 and arguments[field] == ids[0]
        if not match:
            return 0, "wrong_argument_against_programmatic_goal"
    return 1, "matches_programmatic_goal_in_virtual_registry"


def make_rows(goals, pairs, registry):
    """Pure conversion, one candidate pair per input, never gold in model inputs."""
    by_record = {goal["record_id"]: goal for goal in goals}
    if len(by_record) != len(goals):
        raise ValueError("Duplicate generated goal record ID")
    seen_ids = set()
    families = {}
    for pair in pairs:
        case_id, parent_id = pair["pair_id"], pair["record_id"]
        if case_id in seen_ids or parent_id not in by_record:
            raise ValueError("Repeated semantic pair or missing parent")
        seen_ids.add(case_id)
        goal = by_record[parent_id]
        if pair["family_id"] != goal["family_id"] or pair["split"] != goal["split"]:
            raise ValueError("Semantic pair crosses its frozen source family/split")
        if pair["split"] not in EXPECTED_SPLITS:
            raise ValueError("Unexpected original source split")
        if families.setdefault(goal["family_id"], goal["split"]) != goal["split"]:
            raise ValueError("Family leakage")
        if pair.get("text") not in goal["reference_text_variants"]:
            raise ValueError("Pair text does not derive from frozen original goal")
        if pair["y_sem"] not in (0, 1) or pair.get("y_task") is not None:
            raise ValueError("Missing semantic oracle / unexpectedly prefilled task label")
        candidate = _derive_candidate(pair, registry)
        task, reason = _task_proxy(pair, goal, registry, candidate)
        arguments, features, slots, status = candidate
        serialization = json.dumps({"intent": pair["candidate_intent"],
                                     "slots": pair["candidate_slots"]},
                                    sort_keys=True, ensure_ascii=False,
                                    separators=(",", ":"))
        # Training must not receive the original goal, reference label or
        # an oracle correctness bit. Numeric evidence comes from the candidate
        # and fictional registry only; no real ASR/model confidence is invented.
        row = {
            "case_id": case_id, "family_id": goal["family_id"],
            "generator_template_group": goal["template_family_id"],
            "split": pair["split"],
            "observed_text": pair["text"],
            "candidate_text": "Desktop proposal: " + serialization,
            "features": pack_features(features),
            "candidate_fictional_resolution_status": status,
            "candidate_fictional_arguments": arguments,
            "y_sem": int(pair["y_sem"]), "y_task": task,
            "task_proxy_reason": reason,
            "label_origin": "programmatic_synthetic_contrast_and_virtual_goal_oracle",
            "model_observation": False, "human_reviewed": False,
            "audio_recorded": False, "calibration_eligible": False,
            "execution_authorized": False,
        }
        if len(row["features"]) != 2 * len(FEATURE_NAMES):
            raise AssertionError("Verifier numeric features contract changed")
        yield row


def build(out: Path, *, root: Path = SOURCE):
    goals, audited = source_audit(root)
    pairs = [json.loads(line) for line in (root / "semantic_pairs.jsonl").read_text(
        encoding="utf-8").splitlines() if line.strip()]
    registry = synthetic_registry(goals)
    out = _private_target(out)
    if out.exists():
        raise FileExistsError("Training data is write-once; choose a NEW output directory")
    # All data validated before touching output.
    records = list(make_rows(goals, pairs, registry))
    if len(records) != 6080:
        raise ValueError("Source should contain all 6,080 semantic pairs")
    counters = {split: Counter() for split in EXPECTED_SPLITS}
    file_lines = {split: [] for split in EXPECTED_SPLITS}
    for row in records:
        split = row["split"]
        counters[split]["rows"] += 1
        counters[split]["y_sem_" + str(row["y_sem"])] += 1
        counters[split]["y_task_" + str(row["y_task"])] += 1
        file_lines[split].append(json.dumps(row, ensure_ascii=False, sort_keys=True,
                                            separators=(",", ":")) + "\n")
    for split in EXPECTED_SPLITS:
        if counters[split]["rows"] == 0 or counters[split]["y_sem_0"] == 0 or counters[split]["y_sem_1"] == 0:
            raise ValueError("Split lacks semantic binary support")
    manifest = {
        "schema_version": "v3-synthetic-dualhead-training-1",
        "source_manifest_sha256": audited["source_manifest_sha256"],
        "sources": audited["source_jsonl_sha256"],
        "original_generated_goal_count": len(goals), "training_candidate_rows": len(records),
        "human_original_goals": 0, "independently_reviewed_task_labels": 0,
        "real_nlu_model_proposals": 0, "real_ASR_audio": False,
        "fictional_registry_version": registry.workspace_version,
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "feature_order": list(FEATURE_NAMES),
        "split_policy": "preserve_source_parent_family_and_published_six_splits",
        "train_split": "verifier_fit", "selection_split": "model_select",
        "reserve_split": "verifier_reserve",
        "temperature_split": "temperature_calibration",
        "policy_split": "policy_tuning", "untouched_test_split": "final_test",
        "counts": {k: dict(v) for k, v in counters.items()},
        "files": {}, "training_scope": "synthetic_proxy_only",
        "deployment_calibration_allowed": False, "real_task_correctness_validated": False,
        "limitations": [
            "Candidate examples are programmatically produced, not frozen local model proposals.",
            "Task labels are a virtual-registry agreement oracle, never Windows postconditions.",
            "FIND_FILE positive outcomes are unknown without actual search-result evidence.",
            "Model features exclude original goal, oracle task label, and non-existent ASR confidences.",
            "Split-specific fixed templates give limited grammar diversity; not a natural held-out benchmark.",
            "Train only from verifier_fit and select only from model_select; never tune on final_test.",
            "A trained synthetic Task Head must not enable automatic file operations or production calibration.",
        ],
    }
    out.mkdir(parents=True, exist_ok=False)
    for split, data in file_lines.items():
        payload = "".join(data).encode("utf-8")
        path = out / (split + ".jsonl")
        with path.open("xb") as stream:
            stream.write(payload)
        manifest["files"][path.name] = {"sha256": _sha(payload),
                                        "rows": counters[split]["rows"]}
    with (out / "MANIFEST.json").open("x", encoding="utf-8") as stream:
        json.dump(manifest, stream, indent=2, ensure_ascii=False, sort_keys=True)
        stream.write("\n")
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    result = build(args.out)
    print(json.dumps({"training_rows": result["training_candidate_rows"],
                      "counts": result["counts"],
                      "human_original_goals": 0, "training_scope": "synthetic_proxy_only",
                      "task_head_deployment_allowed": False}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
