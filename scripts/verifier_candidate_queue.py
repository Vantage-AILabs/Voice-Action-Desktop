"""Generate a SYNTHETIC verifier error-review queue from frozen model replays.

Provides automatically labeled *proxy* examples suitable only for a clearly
separate synthetic-domain research experiment. These labels are NOT human
judgments, trusted Windows snapshots, live Q_task gold, or calibration data.
"""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path

from scripts.calibration_lab import load_jsonl


def proxy_label_records(cases: list[dict], observations: list[dict], *, backend: str):
    by_id = {c["id"]: c for c in cases}
    if len(by_id) != len(cases) or len(observations) != len(cases):
        raise ValueError("Unique, one-per-case model observations required")
    emitted = []
    seen = set()
    for row in observations:
        rid = row.get("id")
        if rid not in by_id or rid in seen or row.get("producer") != "real_model":
            raise ValueError("Unexpected ID, repeated case or non-model predictions")
        seen.add(rid)
        case = by_id[rid]
        if row.get("run") != 0:
            raise ValueError("Proxy queue must use one inference pass per input")
        eligible = row.get("status") == "observed"
        y_sem = (int(row.get("intent_correct") is True and row.get("slots_exact") is True)
                 if eligible else None)
        # Only complete, unambiguous proposals have a synthetic task label.
        if not eligible or case["intent"] in {"NO_ACTION", "OOS", "FIND_FILE"}:
            y_task = None
        elif row.get("wrong_action_candidate") is True:
            y_task = 0
        elif (row.get("resolution_status") == "complete"
              and row.get("intent_correct") is True
              and row.get("proposal_exact") is True
              and not case.get("expect_clarification", False)
              and row.get("entity_target_exact") is not False):
            y_task = 1
        else:
            y_task = None
        if row.get("wrong_action_candidate"):
            priority = "high_wrong_action_candidate"
        elif row.get("intent_correct") is False or row.get("slots_exact") is False:
            priority = "medium_parser_error"
        elif row.get("resolution_status") != "complete":
            priority = "low_unresolved"
        else:
            priority = "low_match"
        emitted.append({
            "case_id": rid, "family_id": case["family_id"],
            "split": case["split"], "scenario": case.get("scenario"),
            "backend": backend, "intent": case["intent"],
            "predicted_intent": row.get("predicted_intent"),
            "reference_text": case.get("reference_text"),
            "observed_text": case["text"],
            "gold_slots": case["slots"],
            "gold_intended_entities": case.get("intended_entities", {}),
            "synthetic_proxy_y_sem": y_sem,
            "synthetic_proxy_y_task": y_task,
            "human_reviewed": False,
            "real_asr": False,
            "provenance": "generated_text_and_model_predictions_proxy_only",
            "calibration_eligible": False,
            "live_execution_authorized": False,
            "review_priority": priority,
        })
    return emitted


def write_proxy_queue(cases_path: Path, observations_path: Path,
                      target: Path, *, backend: str):
    cases = load_jsonl(cases_path)
    if any(c.get("provenance") != "synthetic_text_stress_v1" for c in cases):
        raise ValueError("Only fresh generated synthetic text suites accepted")
    observed = load_jsonl(observations_path)
    rows = proxy_label_records(cases, observed, backend=backend)
    path = Path(target)
    if path.exists():
        raise FileExistsError("Review queue must not overwrite")
    path.write_text("".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n"
                            for r in rows), encoding="utf-8")
    return {"count": len(rows),
            "synthetic_positive_task_proxy": sum(r["synthetic_proxy_y_task"] == 1 for r in rows),
            "synthetic_negative_task_proxy": sum(r["synthetic_proxy_y_task"] == 0 for r in rows),
            "unknown_task_proxy": sum(r["synthetic_proxy_y_task"] is None for r in rows),
            "priority": dict(Counter(r["review_priority"] for r in rows)),
            "usable_for_deployment_calibration": False,
            "training_executed": False}


__all__ = ["proxy_label_records", "write_proxy_queue"]
