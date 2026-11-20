"""Run the full existing Synthetic Desktop V2 corpus with real frozen local NLU.

This is NOT the independent human-original-goal collection stage:
  - 1,520 programmatically generated goals, two text variants per goal
  - 6,080 programmatic semantic candidate contrasts (not model observations)
  - 360 scripted clarification cases (not model observations)
The run performs 3,040 text-to-proposal attempts per selected backend in
DesktopDryRun, never invokes real Windows actions or Verifier Q_task.

No human_goals.csv, manual original-goal authoring or approved OS workspace
is required. All entities are isolated fictional Registry records.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
from uuid import uuid4

from scripts.v3_stage4_collect import _config, _release_lock
from scripts.v3_stage4_full import _private_target

SOURCE = (Path(__file__).resolve().parents[1]
          / "data" / "synthetic" / "Voice_Assistant_Dataset_V2")
EXPECTED_COUNTS = {"original_goals.jsonl": 1520,
                   "semantic_pairs.jsonl": 6080,
                   "dialogue_cases.jsonl": 360}
BACKENDS = {"qwen": ("qwen_4b_qlora", "qwen_only"),
            "distilbert": ("distilbert_t36", "distilbert_only")}
ENTITY_TYPES = {"APP": "app", "SOURCE": "file", "DESTINATION": "folder"}


def _sha(data: bytes) -> str:
    return sha256(data).hexdigest()


def _json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def source_audit(root: Path = SOURCE):
    """Verify all three frozen synthetic sources and limits, without mutating."""
    root = Path(root)
    manifest = _json(root / "manifest.json")
    files = {}
    for filename, count in EXPECTED_COUNTS.items():
        payload = (root / filename).read_bytes()
        declared = manifest["artifacts"][filename]
        # Git on Windows may convert committed LF JSONL to CRLF at checkout.
        # Accept ONLY an exact byte match OR the original, canonical LF bytes
        # after reversible CRLF -> LF normalization. All other changes fail.
        original = payload
        if len(original) != declared["bytes"] or _sha(original) != declared["sha256"]:
            original = payload.replace(b"\r\n", b"\n")
        if len(original) != declared["bytes"] or _sha(original) != declared["sha256"]:
            raise ValueError("Synthetic V2 source digest mismatch: " + filename)
        rows = [json.loads(line) for line in original.decode("utf-8").splitlines()
                if line.strip()]
        if len(rows) != count:
            raise ValueError("Unexpected frozen Synthetic V2 record count")
        files[filename] = rows
    goals = files["original_goals.jsonl"]
    pairs = files["semantic_pairs.jsonl"]
    if len({r["record_id"] for r in goals}) != len(goals):
        raise ValueError("Repeated source record ID")
    parent = {r["record_id"]: r for r in goals}
    if any(r.get("source_kind") != "generated_text_only" or
           r.get("verified_human_speech") is not False or
           len(r.get("reference_text_variants", [])) != 2 or
           r.get("task_label") is not None for r in goals):
        raise ValueError("Synthetic V2 source provenance/gold assumptions changed")
    if len({r["pair_id"] for r in pairs}) != len(pairs):
        raise ValueError("Repeated synthetic contrast ID")
    if any(r["record_id"] not in parent or
           r.get("y_sem") not in (0, 1) or
           r.get("y_task") is not None or
           r.get("calibration_deployment_eligible") is not False for r in pairs):
        raise ValueError("Synthetic semantic pairs cannot be promoted to real task gold")
    counts = Counter(r["y_sem"] for r in pairs)
    if counts != {0: 3040, 1: 3040}:
        raise ValueError("Unexpected synthetic semantic contrast balance")
    identities = {(r["record_id"], i) for r in goals for i in range(2)}
    return goals, {"source_domain": "generated_desktop_v2_text_only",
                   "schema_version": "v3-synthetic-source-audit-1",
                   "source_manifest_sha256": _sha((root / "manifest.json").read_bytes()),
                   "source_jsonl_sha256": {p: manifest["artifacts"][p]["sha256"]
                                           for p in EXPECTED_COUNTS},
                   "original_goals": len(goals),
                   "human_original_goals": 0,
                   "model_text_inputs_per_backend": len(identities),
                   "semantic_contrasts": len(pairs),
                   "scripted_dialogue_cases": len(files["dialogue_cases.jsonl"]),
                   "semantic_contrast_positives": counts[1],
                   "semantic_contrast_negatives": counts[0],
                   "genuine_human_task_gold": 0,
                   "live_q_task_supported": False,
                   "calibration_eligible": False}


def synthetic_registry(goals):
    """Only fictional entities from synthetic original slot references."""
    from src.resolver.er_runtime import Registry
    values = {}
    for r in goals:
        for slot in r["offline_original_goal"]["slots"]:
            kind = ENTITY_TYPES.get(slot["slot_type"])
            if kind is not None:
                value = slot["value"]
                if not isinstance(value, str) or not value.strip():
                    raise ValueError("Synthetic slot entity must have a name")
                key = (kind, value)
                if key not in values:
                    identifier = "synthetic_" + kind + "_" + _sha(
                        (kind + "\0" + value).encode("utf-8"))[:24]
                    values[key] = {"entity_id": identifier,
                                   "entity_type": kind, "name": value,
                                   "aliases": [], "active": True,
                                   "canonical_location": "synthetic://no-windows-access/" + identifier}
    if not values:
        raise ValueError("No synthetic entities")
    canonical = sorted(values.values(), key=lambda r: r["entity_id"])
    version = "synthetic-v2-" + _sha(json.dumps(
        canonical, sort_keys=True, separators=(",", ":")).encode())[:24]
    return Registry(canonical, version)


def _expected(goal, proposal, registry):
    """Synthetic reference check; NEVER independent human y_task."""
    expected = goal["offline_original_goal"]
    if proposal is None:
        return False
    if proposal["intent"] != expected["intent"]:
        return False
    if expected["intent"] in ("NO_ACTION", "OOS"):
        return proposal["resolution_status"] == expected["resolution_status"]
    if expected["intent"] == "FIND_FILE":
        return proposal["arguments"].get("query") == next(
            (s["value"] for s in expected["slots"] if s["slot_type"] == "QUERY"), None)
    roles = {"APP": "app_id", "SOURCE": "source_id",
             "DESTINATION": "destination_id", "NEW_NAME": "new_name"}
    for slot in expected["slots"]:
        role = slot["slot_type"]
        field = roles.get(role)
        if field is None:
            continue
        if role == "NEW_NAME":
            # RENAME_FILE resolves spoken "dot pdf" to ".pdf". Compare the
            # canonical target, not the raw audio/text slot phrase.
            from src.shared.rename_target import canonical_rename_target
            expected_value = (canonical_rename_target(slot["value"])
                              if expected["intent"] == "RENAME_FILE" else slot["value"])
            match = proposal["arguments"].get(field) == expected_value
        else:
            kind = ENTITY_TYPES[role]
            ids = registry.exact_ids(slot["value"], kind)
            match = len(ids) == 1 and proposal["arguments"].get(field) == ids[0]
        if not match:
            return False
    # This is an offline reference comparison only, not OS postcondition success.
    return True


def _key(backend, goal, variant):
    return f"{backend}|{goal['record_id']}|{variant}"


def _attempt(goal, variant, backend, model, registry):
    from src.integration.dry_run import DesktopDryRun
    from src.nlu.unified_runtime import UnifiedNLURuntime
    from src.resolver.er_runtime import Resolver
    from src.shared.contracts import ASRResult

    text = goal["reference_text_variants"][variant]
    name, mode = BACKENDS[backend]
    request_id = uuid4().hex
    asr = ASRResult("0.1", request_id, text, "ok",
                    "synthetic-desktop-text-v2-not-asr", 0.0)
    runtime = UnifiedNLURuntime(Resolver(registry),
                                qwen=model if backend == "qwen" else None,
                                distilbert=model if backend == "distilbert" else None,
                                mode=mode)
    observation = DesktopDryRun(runtime, verifier=None).run_asr(asr)
    if observation.get("execution_authorized") is not False:
        raise ValueError("DryRun execution guarantee violated")
    nlu = observation.get("nlu_result") or {}
    predicted = nlu.get("nlu")
    proposal = observation.get("action_proposal")
    expected = goal["offline_original_goal"]
    expected_slots = {(v["slot_type"], v["value"]) for v in expected["slots"]}
    actual_slots = (None if predicted is None else
                    {(v["role"], v["value"]) for v in predicted["slots"]})
    return {
        "case_key": _key(backend, goal, variant),
        "source_record_id": goal["record_id"], "family_id": goal["family_id"],
        "split": goal["split"], "variant": variant,
        "backend": name, "producer": "actual_local_frozen_NLU_on_synthetic_text",
        "synthetic_reference_text": text,
        "gold_intent_source": "generated_desktop_v2_programmatic",
        "synthetic_expected_intent": expected["intent"],
        "predicted_intent": predicted["intent"] if predicted else None,
        "intent_exact_synthetic": predicted is not None and predicted["intent"] == expected["intent"],
        "slots_exact_synthetic": actual_slots is not None and actual_slots == expected_slots,
        "proposal_reference_match_synthetic": _expected(goal, proposal, registry),
        "wrong_executable_candidate_on_nonaction": (expected["intent"] in ("NO_ACTION", "OOS")
            and proposal is not None and proposal["intent"] not in ("NO_ACTION", "OOS")
            and proposal["resolution_status"] == "complete"),
        "proposal_resolution_status": (proposal.get("resolution_status") if proposal else None),
        "pipeline_status": observation.get("pipeline_status"),
        "model_attempts": nlu.get("backend_attempts", []),
        "model_status": ("observed" if proposal is not None else "unavailable"),
        "q_sem": None, "q_task": None, "y_task": None,
        "human_reviewed": False, "calibration_eligible": False,
        "execution_authorized": False, "os_mutations_performed": 0,
    }


def _validate_observations(path, expected_keys):
    by_key = {}
    if not path.exists():
        return by_key
    for row in _jsonl(path):
        key = row.get("case_key")
        if key not in expected_keys or key in by_key:
            raise ValueError("Unexpected/duplicate synthetic observation in partial run")
        if row.get("calibration_eligible") is not False or row.get("y_task") is not None:
            raise ValueError("Synthetic observations cannot be promoted to human gold")
        by_key[key] = row
    return by_key


def _aggregate(rows, expected_per_backend):
    overall = {}
    for backend, expected in expected_per_backend.items():
        subset = [r for r in rows.values() if r["backend"] == BACKENDS[backend][0]]
        counts = Counter(r["model_status"] for r in subset)
        observed = [r for r in subset if r["model_status"] == "observed"]
        overall[backend] = {
            "expected_total": expected, "recorded": len(subset),
            "not_yet_attempted": expected - len(subset),
            "completed_model_proposals": counts["observed"],
            "unavailable_model_proposals": counts["unavailable"],
            "synthetic_intent_exact": sum(r["intent_exact_synthetic"] for r in subset),
            "synthetic_slots_exact": sum(r["slots_exact_synthetic"] for r in subset),
            "synthetic_proposal_reference_match": sum(
                r["proposal_reference_match_synthetic"] for r in subset),
            "wrong_executable_candidate_on_synthetic_nonaction": sum(
                r["wrong_executable_candidate_on_nonaction"] for r in subset),
            "unconditional_intent_accuracy": (sum(r["intent_exact_synthetic"] for r in subset) / expected
                                               if expected else None),
            "note": "Synthetic reference comparisons, denominator includes missing/unavailable results; no real ASR, human y_task, verifier or OS execution.",
        }
    return overall


def run_full(config, root: Path, output: Path, *,
             backends=("qwen", "distilbert"), model_factory=None,
             resume=False, output_fn=print):
    """Read-only full synthetic inference, exclusive write-once output + resume."""
    if not backends or len(set(backends)) != len(backends) or any(b not in BACKENDS for b in backends):
        raise ValueError("Choose unique qwen/distilbert model backends")
    output = _private_target(output)
    goals, audited = source_audit(root)
    registry = synthetic_registry(goals)
    modelspec = config.get("models") or {}
    release_locks = {}
    for backend in backends:
        if backend not in modelspec:
            raise ValueError("Model Lab path missing for " + backend)
        release_locks[backend] = _release_lock(backend, modelspec[backend])
    lock = {
        "schema_version": "v3-full-existing-synthetic-eval-1",
        "source": audited,
        "release_locks": release_locks,
        "synthetic_registry_version": registry.workspace_version,
        "selected_backends": list(backends),
        "model_predictions_from_real_local_weights_expected": True,
        "no_user_workspace_or_os_executor": True,
        "genuine_human_original_goals": 0,
        "deployment_calibration_allowed": False,
    }
    lockbytes = (json.dumps(lock, sort_keys=True, indent=2) + "\n").encode()
    if resume:
        if not output.is_dir() or (output / "RUN_LOCK.json").read_bytes() != lockbytes:
            raise ValueError("Cannot resume: missing run or changed source/release lock")
        if (output / "FINAL_REPORT.json").exists():
            raise FileExistsError("Finished run is immutable; choose a new run ID")
    else:
        output.mkdir(parents=True, exist_ok=False)
        (output / "RUN_LOCK.json").write_bytes(lockbytes)
    goal_runs = [(goal, idx) for goal in goals for idx in range(2)]
    valid_keys = {_key(backend, goal, idx) for backend in backends
                  for goal, idx in goal_runs}
    observations = _validate_observations(output / "observations.jsonl", valid_keys)
    if model_factory is None:
        from src.desktop_app.models import Models
        model_factory = Models
    try:
        with (output / "observations.jsonl").open("a", encoding="utf-8") as stream:
            for backend in backends:
                todo = [(goal, variant) for goal, variant in goal_runs
                        if _key(backend, goal, variant) not in observations]
                if not todo:
                    continue
                output_fn(f"{backend}: {len(todo)} synthetic text cases left; no Windows action.")
                instance = model_factory()
                try:
                    instance.load(backend, modelspec[backend])
                    if backend not in instance.loaded:
                        raise ValueError("Selected backend not available after load")
                    model = instance.loaded[backend]
                    for goal, variant in todo:
                        row = _attempt(goal, variant, backend, model, registry)
                        stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
                        stream.flush()
                        observations[row["case_key"]] = row
                finally:
                    instance.unload()
    except Exception:
        output_fn("Inference stopped. Frozen dataset and completed rows preserved. Use --resume after resolving the error.")
        raise
    if len(observations) != len(valid_keys):
        raise ValueError("Incomplete full synthetic run; may resume")
    metrics = _aggregate(observations, {b: len(goal_runs) for b in backends})
    final = {
        **lock,
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "all_requested_cases_completed": True,
        "observations": len(observations),
        "metrics": metrics,
        "observations_sha256": _sha((output / "observations.jsonl").read_bytes()),
        "actual_local_NLU_inference_executed": True,
        "actual_ASR_audio_evaluated": False,
        "human_goal_count": 0, "independently_reviewed_y_task": 0,
        "calibration_eligible": False, "live_task_head_supported": False,
        "os_mutations_performed": 0,
    }
    with (output / "FINAL_REPORT.json").open("x", encoding="utf-8") as stream:
        json.dump(final, stream, indent=2, sort_keys=True, ensure_ascii=False)
        stream.write("\n")
    return final


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path,
                        help="Saved Model Lab config; default %%LOCALAPPDATA%%/VoiceActionAssistant/desktop-config.json")
    parser.add_argument("--out", type=Path, help="New ignored artifacts/local/... folder")
    parser.add_argument("--backends", choices=("qwen", "distilbert", "qwen,distilbert"),
                        default="qwen,distilbert")
    parser.add_argument("--resume", action="store_true", help="Resume interrupted run with identical source/model hashes")
    parser.add_argument("--verify-data-only", action="store_true",
                        help="Verify all 1,520/6,080/360 synthetic source rows without using models")
    args = parser.parse_args(argv)
    if args.verify_data_only:
        _, report = source_audit()
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0
    if args.out is None:
        parser.error("--out is required unless --verify-data-only")
    result = run_full(_config(args.config), SOURCE, args.out,
                      backends=tuple(args.backends.split(",")), resume=args.resume)
    print(json.dumps({"model_results": result["metrics"],
                      "source_domain": "generated_desktop_v2_text_only",
                      "actual_ASR_audio_evaluated": False,
                      "independent_human_task_gold": False,
                      "deployment_calibration_allowed": False}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
