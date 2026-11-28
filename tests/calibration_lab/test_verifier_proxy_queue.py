"""Verifier proxy-label queue remains distinct from real calibration evidence."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.calibration_lab import load_jsonl, replay, audit_scored
from scripts.calibration_lab_suites import write_suite
from scripts.verifier_candidate_queue import write_proxy_queue


def test_extended_model_replay_builds_only_synthetic_verifier_queue(tmp_path):
    data = tmp_path / "suite"
    write_suite(data, "balanced")
    cases = load_jsonl(data / "cases.jsonl")
    predictions = tmp_path / "predictions.jsonl"
    predictions.write_text("".join(json.dumps({
        "id": row["id"], "producer": "real_model",
        "asr_text": row["text"], "intent": row["intent"], "slots": row["slots"]
    }) + "\n" for row in cases), encoding="utf-8")
    out = tmp_path / "observed"
    replay(SimpleNamespace(
        cases=data / "cases.jsonl", registry=data / "registry.json",
        predictions=predictions, repeat=1, include_text=False, out=out))
    saved = tmp_path / "proxy_queue.jsonl"
    summary = write_proxy_queue(data / "cases.jsonl",
                                out / "observations.jsonl", saved,
                                backend="distilbert")
    assert summary["count"] == 256
    assert summary["synthetic_positive_task_proxy"] > 0
    assert summary["unknown_task_proxy"] > 0
    assert summary["usable_for_deployment_calibration"] is False
    assert summary["training_executed"] is False
    rows = load_jsonl(saved)
    assert all(r["calibration_eligible"] is False and
               r["real_asr"] is False and
               r["human_reviewed"] is False for r in rows)
    assert {r["split"] for r in rows} == {
        "fit", "temperature_calibration", "holdout"}
    # These are explicitly NOT accepted by the real-score calibration gateway.
    with pytest.raises(ValueError, match="Synthetic or unreviewed"):
        audit_scored([{
            "request_id": rows[0]["case_id"], "head": "q_task",
            "family_id": rows[0]["family_id"], "split": "fit",
            "provenance": rows[0]["provenance"],
            "approval_basis": "independent_human_gold",
            "model_fingerprint": "synthetic-lab-not-a-real-checkpoint",
            "logit": 0.3, "label": 0,
        }])
