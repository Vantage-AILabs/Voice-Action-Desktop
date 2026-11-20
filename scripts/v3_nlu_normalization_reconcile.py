"""Reconcile frozen synthetic RENAME reference after spoken-name normalization.

IMPORTANT:
- READ-ONLY original RUN_LOCK/FINAL_REPORT/observations. Never overwrite.
- Source's RENAME_FILE spoken "dot pdf" is normalized to ".pdf" by the
  production resolver. The old _expected() compared the canonical proposal
  to the raw reference, causing 96 Qwen and 8 T36 apparent failures.
- This tool checks the frozen source family and exact known intent/slots,
  available completed proposal status, and full SHA-256 accounting. It reports
  a deterministic canonicalization *inference*; the 6080-run did NOT retain
  the raw proposal args, so no actual predictions are fabricated.
- This is synthetic NLU metric reconciliation, NOT Verifier Q_task validation,
  OS task verification, or permission to execute Windows operations.

Run:
 py -3.11 -m scripts.v3_nlu_normalization_reconcile \
   --run artifacts/local/v3/synthetic/full-v2-001 \
   --out artifacts/local/v3/analysis/full-v2-001-normalization
"""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from scripts.v3_stage4_full import _private_target
from scripts.v3_nlu_archive_analysis import digest
from scripts.v3_synthetic_auto import source_audit, synthetic_registry
from src.shared.rename_target import canonical_rename_target

BACKENDS = {"qwen": "qwen_4b_qlora", "distilbert": "distilbert_t36"}


def normalization_only_mismatch(row: dict, goal: dict) -> bool:
    """Detect a known deterministic RAW-vs-CANONICAL reference disagreement.

    These conditions are necessary and sufficient *under the pinned code's
    deterministic resolver and unique synthetic entity IDs*; we have no
    reconstructed raw proposal, so classify as "inferred", not observed.
    """
    expected = goal["offline_original_goal"]
    if (expected["intent"] != "RENAME_FILE"
            or row.get("synthetic_expected_intent") != "RENAME_FILE"
            or row.get("predicted_intent") != "RENAME_FILE"
            or row.get("model_status") != "observed"
            or row.get("proposal_resolution_status") != "complete"
            or row.get("intent_exact_synthetic") is not True
            or row.get("slots_exact_synthetic") is not True
            or row.get("proposal_reference_match_synthetic") is not False):
        return False
    slots = expected.get("slots", [])
    roles = {x["slot_type"]: x["value"] for x in slots}
    if set(roles) != {"SOURCE", "NEW_NAME"} or len(slots) != 2:
        return False
    raw_name = roles["NEW_NAME"]
    return canonical_rename_target(raw_name) != raw_name


def reconcile(run: Path, out: Path):
    run = Path(run)
    report = json.loads((run / "FINAL_REPORT.json").read_text(encoding="utf-8"))
    lock = json.loads((run / "RUN_LOCK.json").read_text(encoding="utf-8"))
    if (report.get("schema_version") != "v3-full-existing-synthetic-eval-1"
            or report.get("all_requested_cases_completed") is not True
            or report.get("actual_local_NLU_inference_executed") is not True
            or report.get("execution_authorized") is True
            or report.get("os_mutations_performed") != 0
            or report.get("source") != lock.get("source")
            or set(report.get("metrics", {})) != set(BACKENDS)
            or report.get("selected_backends") != ["qwen", "distilbert"]):
        raise ValueError("Unrecognized original frozen synthetic NLU run")

    observations = run / "observations.jsonl"
    if digest(observations) != report.get("observations_sha256"):
        raise ValueError("Frozen observations checksum mismatch")
    goals, source_audited = source_audit()
    if source_audited["source_jsonl_sha256"] != report["source"]["source_jsonl_sha256"]:
        raise ValueError("Source JSONL checksum mismatch against run")
    if source_audited["source_manifest_sha256"] != report["source"]["source_manifest_sha256"]:
        raise ValueError("Source manifest mismatch against run")
    by_id = {r["record_id"]: r for r in goals}
    registry = synthetic_registry(goals)
    counts = {b: Counter() for b in BACKENDS}
    inferred_cases = []
    seen = set()

    with observations.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            key = row.get("case_key")
            parts = key.split("|") if isinstance(key, str) else []
            if (len(parts) != 3 or parts[0] not in BACKENDS
                    or key in seen or row.get("source_record_id") not in by_id
                    or parts[1] != row["source_record_id"]
                    or parts[2] != str(row.get("variant"))
                    or row.get("backend") != BACKENDS[parts[0]]):
                raise ValueError("Duplicate or invalid frozen observation identity")
            seen.add(key)
            backend = parts[0]
            goal = by_id[parts[1]]
            if (row.get("family_id") != goal["family_id"]
                    or row.get("split") != goal["split"]
                    or row.get("synthetic_expected_intent") != goal["offline_original_goal"]["intent"]
                    or row.get("synthetic_reference_text") != goal["reference_text_variants"][int(parts[2])]):
                raise ValueError("Original-case identity changed")
            ctr = counts[backend]
            ctr["total"] += 1
            ctr["raw_matches"] += int(row["proposal_reference_match_synthetic"])
            if normalization_only_mismatch(row, goal):
                expected = {s["slot_type"]: s["value"]
                            for s in goal["offline_original_goal"]["slots"]}
                # Source role must match a unique entity in the *frozen fictional*
                # approved registry. Do not infer match from ambiguous entities.
                if len(registry.exact_ids(expected["SOURCE"], "file")) != 1:
                    raise ValueError("Synthetic source unexpectedly unresolved")
                ctr["canonicalization_only_inferred"] += 1
                inferred_cases.append({
                    "case_key": key, "family_id": goal["family_id"],
                    "split": goal["split"], "backend": backend,
                    "spoken_new_name": expected["NEW_NAME"],
                    "canonical_new_name": canonical_rename_target(expected["NEW_NAME"]),
                    "classification": "inferred_reference_normalization_mismatch",
                    "full_selected_proposal_archived": False,
                    "human_or_os_validated": False,
                })

    if len(seen) != report["observations"]:
        raise ValueError("Original observations do not match final count")
    for backend in BACKENDS:
        ctr = counts[backend]
        original = report["metrics"][backend]
        if ctr["total"] != original["expected_total"] or ctr["raw_matches"] != original["synthetic_proposal_reference_match"]:
            raise ValueError("Reconciliation disagrees with frozen report")
        ctr["reconciled_matches_inferred"] = ctr["raw_matches"] + ctr["canonicalization_only_inferred"]
        ctr["remaining_disagreements"] = ctr["total"] - ctr["reconciled_matches_inferred"]
        ctr["reconciled_agreement_rate_inferred"] = ctr["reconciled_matches_inferred"] / ctr["total"]
    output = {
        "schema_version": "v3-nlu-normalization-reconciliation-1",
        "source_report_sha256": digest(run / "FINAL_REPORT.json"),
        "source_observations_sha256": report["observations_sha256"],
        "source_manifest_sha256": source_audited["source_manifest_sha256"],
        "source_model_weights_altered": False, "source_observations_altered": False,
        "inference_repeated": False, "actual_proposal_arguments_reconstructed": False,
        "corrected_comparison_type": "inferred_from_frozen_exact_intent_slots_and_pinned_resolver_rule",
        "counts": {k: dict(v) for k, v in counts.items()},
        "observed_accuracy_claim": False,
        "task_head_validated": False, "verifier_evaluated": False,
        "real_windows_success_claim": False,
        "warning": ("Retrospective canonicalization-compatible NLU match is inferred "
                    "from exact intent/slots + unique fictional registry under frozen "
                    "resolver code; 6080 original traces did not preserve complete "
                    "proposal arguments. This report does not replace historical metric."),
    }
    out = _private_target(Path(out))
    if out.exists():
        raise FileExistsError("Never overwrite an existing reconciliation")
    out.mkdir(parents=True, exist_ok=False)
    (out / "NORMALIZATION_AUDIT.json").write_text(
        json.dumps(output, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8")
    with (out / "NORMALIZATION_CASES.jsonl").open("x", encoding="utf-8", newline="\n") as stream:
        for row in inferred_cases:
            stream.write(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n")
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    r = reconcile(args.run, args.out)
    print(json.dumps({"inference_repeated": False,
                      "historical_report_preserved": True,
                      "inferred_reconciled_counts": r["counts"],
                      "verifier_evaluated": False}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
