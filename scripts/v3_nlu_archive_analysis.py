"""Audit one completed 6,080-case synthetic NLU archive WITHOUT re-running models.

Reads existing RUN_LOCK.json, observations.jsonl and FINAL_REPORT.json;
confirms SHA-256, exact case totals and reported aggregate numbers; writes an
immutable per-intent/backend/split failure index. This is NOT Verifier inference,
ground truth, calibration or Windows execution.

py -3.11 -m scripts.v3_nlu_archive_analysis --run artifacts/local/v3/synthetic/full-v2-001 --out artifacts/local/v3/analysis/full-v2-001
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

from scripts.v3_stage4_full import _private_target

BACKEND_PRODUCERS = {"qwen": "qwen_4b_qlora", "distilbert": "distilbert_t36"}
FIELDS = {
    "intent_exact": "intent_exact_synthetic",
    "slots_exact": "slots_exact_synthetic",
    "proposal_exact": "proposal_reference_match_synthetic",
}


def digest(path: Path) -> str:
    h = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def audit(run: Path, out: Path):
    run = Path(run)
    report = json.loads((run / "FINAL_REPORT.json").read_text(encoding="utf-8"))
    lock = json.loads((run / "RUN_LOCK.json").read_text(encoding="utf-8"))
    raw = run / "observations.jsonl"
    if (report.get("schema_version") != "v3-full-existing-synthetic-eval-1"
            or report.get("all_requested_cases_completed") is not True
            or report.get("actual_local_NLU_inference_executed") is not True
            or report.get("actual_ASR_audio_evaluated") is not False
            or report.get("os_mutations_performed") != 0
            or report.get("deployment_calibration_allowed") is not False
            or report.get("genuine_human_original_goals") != 0
            or report.get("source") != lock.get("source")
            or report.get("release_locks") != lock.get("release_locks")
            or report.get("selected_backends") != lock.get("selected_backends")):
        raise ValueError("Incomplete, altered, or incompatible synthetic NLU report")
    observed_sha = digest(raw)
    if report.get("observations_sha256") != observed_sha:
        raise ValueError("Frozen observations.jsonl checksum mismatch")
    expected = {name: report["metrics"][name]["expected_total"]
                for name in report["selected_backends"]}
    if set(expected) != set(BACKEND_PRODUCERS):
        raise ValueError("Expected both frozen Qwen and DistilBERT")
    seen = set()
    aggregates = {
        "backend": defaultdict(Counter),
        "intent": defaultdict(Counter),
        "split": defaultdict(Counter),
    }
    families = set()
    errors = []
    with raw.open(encoding="utf-8") as rows:
        for line_no, line in enumerate(rows, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            key = row.get("case_key")
            parts = key.split("|") if isinstance(key, str) else []
            backend = parts[0] if parts else None
            if (backend not in expected or len(parts) != 3
                    or parts[1] != row.get("source_record_id")
                    or parts[2] != str(row.get("variant")) or key in seen
                    or row.get("backend") != BACKEND_PRODUCERS[backend]
                    or not isinstance(row.get("synthetic_expected_intent"), str)
                    or not isinstance(row.get("split"), str)
                    or not isinstance(row.get("family_id"), str)):
                raise ValueError(f"Invalid or duplicate source identity at row {line_no}")
            if (row.get("model_status") not in ("observed", "unavailable")
                    or row.get("human_reviewed") is not False
                    or row.get("calibration_eligible") is not False
                    or row.get("y_task") is not None
                    or row.get("execution_authorized") is not False
                    or any(type(row.get(v)) is not bool for v in FIELDS.values())
                    or type(row.get("wrong_executable_candidate_on_nonaction")) is not bool):
                raise ValueError(f"Not a safe original synthetic NLU observation at row {line_no}")
            seen.add(key)
            intent, split, family = row["synthetic_expected_intent"], row["split"], row["family_id"]
            families.add(family)
            for dimension, group in (
                ("backend", backend), ("intent", backend + "/" + intent),
                ("split", backend + "/" + split),
            ):
                counter = aggregates[dimension][group]
                counter["total"] += 1
                counter["available"] += int(row["model_status"] == "observed")
                counter["unavailable"] += int(row["model_status"] == "unavailable")
                counter["unsafe_nonaction"] += int(row["wrong_executable_candidate_on_nonaction"])
                for name, field in FIELDS.items():
                    counter[name] += int(row[field])
            if (row["model_status"] == "unavailable"
                    or any(not row[field] for field in FIELDS.values())):
                errors.append({
                    "case_key": key, "backend": backend, "family_id": family,
                    "split": split, "synthetic_expected_intent": intent,
                    "predicted_intent": row.get("predicted_intent"),
                    "model_status": row["model_status"],
                    **{field: row[field] for field in FIELDS.values()},
                    "full_model_proposal_in_source_archive": False,
                })
    if len(seen) != report.get("observations") or len(seen) != sum(expected.values()):
        raise ValueError("Observation archive incomplete")
    mapping = {
        "total": "recorded", "available": "completed_model_proposals",
        "unavailable": "unavailable_model_proposals",
        "unsafe_nonaction": "wrong_executable_candidate_on_synthetic_nonaction",
        "intent_exact": "synthetic_intent_exact",
        "slots_exact": "synthetic_slots_exact",
        "proposal_exact": "synthetic_proposal_reference_match",
    }
    for backend, count in expected.items():
        values = aggregates["backend"][backend]
        if values["total"] != count or any(
                values[key] != report["metrics"][backend][source]
                for key, source in mapping.items()):
            raise ValueError("Source rows disagree with final report")
    result = {
        "schema_version": "v3-frozen-nlu-archive-analysis-1",
        "input_observations_sha256": observed_sha,
        "input_final_report_sha256": digest(run / "FINAL_REPORT.json"),
        "observations": len(seen), "error_case_keys": len(errors),
        "distinct_families": len(families),
        "counts": {k: {label: dict(v) for label, v in sorted(table.items())}
                   for k, table in aggregates.items()},
        "origin": "actual_local_NLU_on_generated_synthetic_text",
        "contains_complete_selected_proposal": False,
        "contains_raw_verifier_head_logits": False,
        "calibration_eligible": False,
        "real_windows_task_validated": False,
        "repeat_full_6080_nlu_run": False,
        "next": "Capture full proposal/feature evidence in a separate verifier study; the existing archive is a read-only NLU baseline.",
    }
    out = _private_target(Path(out))
    if out.exists():
        raise FileExistsError("Analysis output already exists; do not overwrite")
    out.mkdir(parents=True, exist_ok=False)
    (out / "ARCHIVE_ANALYSIS.json").write_text(
        json.dumps(result, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8")
    with (out / "FAILURE_INDEX.jsonl").open("x", encoding="utf-8", newline="\n") as stream:
        for row in errors:
            stream.write(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    result = audit(args.run, args.out)
    print(json.dumps({
        "archive_verified": True, "observations": result["observations"],
        "error_case_keys": result["error_case_keys"],
        "distinct_families": result["distinct_families"],
        "verifier_training_from_this_archive_directly_valid": False,
        "repeat_6080_required": False,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
