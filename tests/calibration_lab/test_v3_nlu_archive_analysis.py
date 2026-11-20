"""Pure-file tests for complete V3 archive accounting; does not load models."""
from hashlib import sha256
import json
from pathlib import Path

import pytest

from scripts import v3_nlu_archive_analysis as script


def fake_completed_run(root):
    root.mkdir()
    lock = {
        "source": {"synthetic": True},
        "release_locks": {"qwen": {"hash": "a"}, "distilbert": {"hash": "b"}},
        "selected_backends": ["qwen", "distilbert"],
    }
    (root / "RUN_LOCK.json").write_text(json.dumps(lock), encoding="utf-8")
    rows = []
    metrics = {}
    for backend, producer in script.BACKEND_PRODUCERS.items():
        metrics[backend] = {
            "expected_total": 2, "recorded": 2,
            "completed_model_proposals": 1, "unavailable_model_proposals": 1,
            "synthetic_intent_exact": 1, "synthetic_slots_exact": 1,
            "synthetic_proposal_reference_match": 1,
            "wrong_executable_candidate_on_synthetic_nonaction": 0,
        }
        for i in range(2):
            available = i == 0
            rows.append({
                "case_key": f"{backend}|goal-{i}|0", "source_record_id": f"goal-{i}",
                "variant": 0, "backend": producer,
                "synthetic_expected_intent": "OPEN_APP",
                "predicted_intent": "OPEN_APP" if available else None,
                "family_id": f"family-{i}", "split": "final_test",
                "model_status": "observed" if available else "unavailable",
                "human_reviewed": False, "calibration_eligible": False,
                "y_task": None, "execution_authorized": False,
                "intent_exact_synthetic": available,
                "slots_exact_synthetic": available,
                "proposal_reference_match_synthetic": available,
                "wrong_executable_candidate_on_nonaction": False,
            })
    raw = "".join(json.dumps(row) + "\n" for row in rows).encode()
    (root / "observations.jsonl").write_bytes(raw)
    report = {
        "schema_version": "v3-full-existing-synthetic-eval-1",
        "all_requested_cases_completed": True,
        "actual_local_NLU_inference_executed": True,
        "actual_ASR_audio_evaluated": False,
        "os_mutations_performed": 0,
        "deployment_calibration_allowed": False,
        "genuine_human_original_goals": 0,
        "observations": len(rows),
        "observations_sha256": sha256(raw).hexdigest(),
        "metrics": metrics,
        **lock,
    }
    (root / "FINAL_REPORT.json").write_text(json.dumps(report), encoding="utf-8")
    return root


def test_audit_completed_run_reports_errors_without_model_or_user_execution(tmp_path, monkeypatch):
    folder = fake_completed_run(tmp_path / "input")
    monkeypatch.setattr(script, "_private_target", lambda p: Path(p))
    output = tmp_path / "output"
    result = script.audit(folder, output)
    assert result["observations"] == 4
    assert result["error_case_keys"] == 2
    assert result["counts"]["backend"]["distilbert"]["unavailable"] == 1
    assert result["counts"]["intent"]["qwen/OPEN_APP"]["proposal_exact"] == 1
    assert result["distinct_families"] == 2
    assert result["repeat_full_6080_nlu_run"] is False
    assert result["calibration_eligible"] is False
    assert len((output / "FAILURE_INDEX.jsonl").read_text().splitlines()) == 2
    with pytest.raises(FileExistsError):
        script.audit(folder, output)


def test_tamper_and_incomplete_reports_are_rejected(tmp_path, monkeypatch):
    folder = fake_completed_run(tmp_path / "input")
    monkeypatch.setattr(script, "_private_target", lambda p: Path(p))
    observations = folder / "observations.jsonl"
    observations.write_bytes(observations.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="checksum mismatch"):
        script.audit(folder, tmp_path / "bad")
    folder = fake_completed_run(tmp_path / "another")
    report_path = folder / "FINAL_REPORT.json"
    report = json.loads(report_path.read_text())
    report["metrics"]["distilbert"]["completed_model_proposals"] = 2
    report_path.write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(ValueError, match="disagree"):
        script.audit(folder, tmp_path / "bad2")
