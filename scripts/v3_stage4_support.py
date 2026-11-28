"""Stage-4 frozen reviewer-count gate for BOTH actual model producers.

Counts only fully agreed/adjudicated human-provided y_task labels from a
review-audit JSON. This is a provisional arithmetic/provenance gate, NOT
deployment calibration or proof reviewers are independent humans.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

from src.verifier.task_support import task_support
from scripts.v3_verifier_gold import _write_exclusive

SPLITS = ("verifier_reserve", "model_selection",
          "temperature_calibration", "policy_selection", "held_out_test")
BACKENDS = ("qwen_4b_qlora", "distilbert_t36")
VALID_STATES = ("agreed_dual_review", "third_party_adjudicated")


def summarize_audit(path: Path) -> dict:
    report = json.loads(Path(path).read_text(encoding="utf-8"))
    if report.get("schema_version") != "v3-stage4-review-audit-1":
        raise ValueError("Not a verified Stage-4 review-audit report")
    if report.get("deployment_calibration_allowed") is not False:
        raise ValueError("Report must remain non-deployable")
    rows = report.get("labelled_review_rows")
    if not isinstance(rows, list):
        raise ValueError("Missing reviewed rows")
    seen = set()
    data = {backend: {split: [] for split in SPLITS} for backend in BACKENDS}
    other = Counter()
    for row in rows:
        backend = row.get("backend")
        if backend not in BACKENDS:
            raise ValueError("Unrecognized or mixed producer")
        pair = row.get("pair_id")
        head = row.get("head")
        key = (pair, head)
        if key in seen:
            raise ValueError("Repeated pair/head in review audit")
        seen.add(key)
        if head != "task":
            other["semantic_rows"] += 1
            continue
        split = row.get("split")
        if split not in SPLITS:
            raise ValueError("Unknown frozen split")
        state = row.get("review_status")
        label = row.get("label")
        if state in VALID_STATES:
            if type(label) is not int or label not in (0, 1):
                raise ValueError("Resolved two-reviewer label must be 0 or 1")
            data[backend][split].append({
                "request_id": row["case_id"],
                "family_id": row["family_id"],
                "y_task": label,
            })
        else:
            if label is not None:
                raise ValueError("Unresolved/skip reviewer case cannot be a label")
            other["unresolved_task_rows"] += 1

    by_backend = {}
    for backend, buckets in data.items():
        support = task_support(
            buckets["verifier_reserve"],
            buckets["temperature_calibration"],
            buckets["policy_selection"])
        by_backend[backend] = {
            "frozen_reviewed_task_rows": sum(map(len, buckets.values())),
            "per_split_reviewed": {split: len(rows) for split, rows in buckets.items()},
            "per_split_class_labels": {
                split: {"0": sum(r["y_task"] == 0 for r in rows),
                        "1": sum(r["y_task"] == 1 for r in rows)}
                for split, rows in buckets.items()},
            "minimum_task_support_count_gate_met": support["supported"],
            "arithmetic_support": support,
            "human_independence_and_source_provenance_reverified": False,
            "deployment_calibration_eligible": False,
        }

    return {
        "schema_version": "v3-stage4-review-support-count-1",
        "source_review_audit_sha256": __import__("hashlib").sha256(
            Path(path).read_bytes()).hexdigest(),
        "source_head_counts": dict(other),
        "by_backend": by_backend,
        "stage5_live_task_head_training_approved": False,
        "deployment_calibration_allowed": False,
        "note": "Minimum positive/negative reviewer counts are necessary, not sufficient; full provenance/independence and held-out support must be independently verified.",
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    result = summarize_audit(args.audit)
    _write_exclusive(args.out, (json.dumps(result, indent=2, sort_keys=True)
                                + "\n").encode("utf-8"))
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
