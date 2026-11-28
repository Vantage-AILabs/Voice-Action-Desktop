"""V3 synthetic-only reference normalization tests (no NLU/model runs)."""
import hashlib
import json
from pathlib import Path

import pytest

from scripts import v3_nlu_normalization_reconcile as reconcile
from scripts.v3_synthetic_auto import source_audit
from src.shared.rename_target import canonical_rename_target


def test_frozen_source_has_spoken_pdf_cases_and_correct_names():
    goals, _ = source_audit()
    pdf = [g for g in goals if g["offline_original_goal"]["intent"] == "RENAME_FILE"
           and any(s["slot_type"] == "NEW_NAME" and s["value"].endswith(" dot pdf")
                   for s in g["offline_original_goal"]["slots"])]
    # Generator resets "within" on each of the six disjoint splits:
    # 48 original goals, each represented by two text variants = 96 rows.
    assert len(pdf) == 48
    assert canonical_rename_target("report dot pdf") == "report.pdf"
    assert canonical_rename_target("report dot xlsx") == "report dot xlsx"
    goal = pdf[0]
    row = {"synthetic_expected_intent": "RENAME_FILE", "predicted_intent": "RENAME_FILE",
           "model_status": "observed", "proposal_resolution_status": "complete",
           "intent_exact_synthetic": True, "slots_exact_synthetic": True,
           "proposal_reference_match_synthetic": False}
    assert reconcile.normalization_only_mismatch(row, goal)
    assert not reconcile.normalization_only_mismatch({**row, "slots_exact_synthetic": False}, goal)
    assert not reconcile.normalization_only_mismatch({**row, "proposal_resolution_status": "missing_fields"}, goal)
    assert not reconcile.normalization_only_mismatch({**row, "proposal_reference_match_synthetic": True}, goal)


def _synthetic_snapshot_run(path):
    goals, source = source_audit()
    pdf = next(g for g in goals if g["offline_original_goal"]["intent"] == "RENAME_FILE"
               and any(s["slot_type"] == "NEW_NAME" and s["value"].endswith(" dot pdf")
                       for s in g["offline_original_goal"]["slots"]))
    other = next(g for g in goals if g["offline_original_goal"]["intent"] == "OPEN_APP")
    path.mkdir()
    records = []
    for backend, producer in reconcile.BACKENDS.items():
        for goal, match in ((pdf, False), (other, True)):
            records.append({
                "case_key": f"{backend}|{goal['record_id']}|0",
                "source_record_id": goal["record_id"], "family_id": goal["family_id"],
                "split": goal["split"], "variant": 0, "backend": producer,
                "synthetic_expected_intent": goal["offline_original_goal"]["intent"],
                "synthetic_reference_text": goal["reference_text_variants"][0],
                "predicted_intent": goal["offline_original_goal"]["intent"],
                "model_status": "observed", "proposal_resolution_status": "complete",
                "intent_exact_synthetic": True, "slots_exact_synthetic": True,
                "proposal_reference_match_synthetic": match,
            })
    raw = "".join(json.dumps(row) + "\n" for row in records).encode()
    (path / "observations.jsonl").write_bytes(raw)
    lock = {"source": source, "release_locks": {},
            "selected_backends": ["qwen", "distilbert"]}
    (path / "RUN_LOCK.json").write_text(json.dumps(lock), encoding="utf8")
    report = {
        "schema_version": "v3-full-existing-synthetic-eval-1",
        "all_requested_cases_completed": True,
        "actual_local_NLU_inference_executed": True, "os_mutations_performed": 0,
        "source": source, "selected_backends": lock["selected_backends"],
        "observations": 4, "observations_sha256": hashlib.sha256(raw).hexdigest(),
        "metrics": {x: {"expected_total": 2, "synthetic_proposal_reference_match": 1}
                    for x in reconcile.BACKENDS},
    }
    (path / "FINAL_REPORT.json").write_text(json.dumps(report), encoding="utf8")
    return path


def test_reconcile_write_once_pins_source_and_retains_historical_metrics(tmp_path, monkeypatch):
    monkeypatch.setattr(reconcile, "_private_target", lambda p: Path(p))
    original = _synthetic_snapshot_run(tmp_path / "frozen")
    before = hashlib.sha256((original / "FINAL_REPORT.json").read_bytes()).hexdigest()
    result = reconcile.reconcile(original, tmp_path / "reconciled")
    assert result["inference_repeated"] is False
    assert result["counts"]["qwen"]["canonicalization_only_inferred"] == 1
    assert result["counts"]["distilbert"]["canonicalization_only_inferred"] == 1
    assert result["counts"]["qwen"]["reconciled_matches_inferred"] == 2
    assert result["counts"]["qwen"]["raw_matches"] == 1
    assert result["verifier_evaluated"] is False
    assert len((tmp_path / "reconciled/NORMALIZATION_CASES.jsonl").read_text().splitlines()) == 2
    assert hashlib.sha256((original / "FINAL_REPORT.json").read_bytes()).hexdigest() == before
    with pytest.raises(FileExistsError):
        reconcile.reconcile(original, tmp_path / "reconciled")


def test_reconciliation_rejects_changed_observation_bytes(tmp_path, monkeypatch):
    monkeypatch.setattr(reconcile, "_private_target", lambda p: Path(p))
    original = _synthetic_snapshot_run(tmp_path / "frozen")
    with (original / "observations.jsonl").open("a") as stream:
        stream.write(" \n")
    with pytest.raises(ValueError, match="checksum mismatch"):
        reconcile.reconcile(original, tmp_path / "bad")
