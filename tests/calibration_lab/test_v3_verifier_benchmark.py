"""Safety / sampling / metric tests for Stage-01. No GPU, model, OS or executor."""
import hashlib
import json
from pathlib import Path

import pytest

from scripts import v3_verifier_benchmark as b
from scripts.v3_synthetic_auto import source_audit


def _paired_archive(goals):
    rows = {}
    for goal in goals.values():
        for variant in (0, 1):
            for backend in b.BACKENDS:
                key = b._case(backend, goal["record_id"], variant)
                intent = goal["offline_original_goal"]["intent"]
                rows[key] = {
                    "proposal_reference_match_synthetic": not (
                        intent == "RENAME_FILE" and variant == 1
                    ),
                    "model_status": "observed",
                }
    return rows


def test_select_is_deterministic_family_disjoint_paired_and_excludes_final_holdout():
    goals, _ = source_audit()
    by_id = {g["record_id"]: g for g in goals}
    archive = _paired_archive(by_id)
    chosen = b.select_cases(by_id, archive, seed=71,
                            random_per_intent=3, error_per_intent=2)
    again = b.select_cases(by_id, archive, seed=71,
                           random_per_intent=3, error_per_intent=2)
    assert chosen == again
    assert len({r["family_id"] for r in chosen}) == len(chosen)
    assert {r["source_split"] for r in chosen} == {"verifier_reserve"}
    assert {r["source_intent"] for r in chosen} == set(b.INTENTS)
    assert all(r["stratum"] in {"family_sample_diagnostic",
                               "known_nlu_errors_enriched"} for r in chosen)
    assert sum(r["stratum"] == "family_sample_diagnostic" for r in chosen) == 8 * 3
    # Error enrichment must not be passed off as an unbiased accuracy estimate.
    assert any(r["stratum"] == "known_nlu_errors_enriched" for r in chosen)
    with pytest.raises(ValueError, match="untouched final_test"):
        b.select_cases(by_id, archive, split="final_test")


def test_synthetic_labels_separately_refuse_real_task_unknown():
    goals, _ = source_audit()
    by_intent = {}
    for goal in goals:
        by_intent.setdefault(goal["offline_original_goal"]["intent"], goal)
    class Registry:
        pass
    for intent in ("FIND_FILE", "NO_ACTION", "OOS"):
        sem, task = b._oracle_after_inference(
            by_intent[intent], {"nlu_result": {"nlu": None},
                                "action_proposal": None}, Registry())
        assert sem == 0 and task is None
    sem, task = b._oracle_after_inference(
        by_intent["RENAME_FILE"], {"nlu_result": {"nlu": None},
                                   "action_proposal": None}, Registry())
    assert sem == 0 and task == 0  # failed model proposal, not actual OS task success


def test_metrics_include_abstentions_and_do_not_promote_synthetic_thresholds():
    rows = []
    for i, (score, label) in enumerate(((0.95, 1), (0.93, 0),
                                         (0.10, 0), (None, 1))):
        vr = (None if score is None else {
            "status": "research_dual_calibrated", "q_sem": score, "q_task": score,
            "task_head_validated": False})
        rows.append({"synthetic_y_sem_proxy": label, "synthetic_y_task_proxy": label,
                     "verifier_result": vr, "verifier_state": vr["status"] if vr else "not_eligible"})
    result = b._metrics(rows, "sem")
    assert result["known_synthetic_labels"] == 4
    assert result["neural_scores_obtained"] == 3
    assert result["abstentions_or_unscored_known"] == 1
    assert result["false_accepts_proxy"] == 1
    assert result["risk_on_accepted_proxy"] == 0.5
    assert result["not_deployment_calibration"] is True
    assert result["fixed_synthetic_only_threshold"] == 0.9
    assert b._metrics(rows, "task")["fixed_synthetic_only_threshold"] == 0.5
    summary = b._summarize([
        {**row, "backend": "qwen", "stratum": "family_sample_diagnostic",
         "source_intent": "OPEN_APP"} for row in rows
    ], {"case_count": 4, "verifier_model_sha256": "abc", "observations_sha256": "def"})
    assert summary["task_head_validated"] is False
    assert summary["policy_promoted"] is False
    assert summary["report_is_scientific_deployment_validation"] is False


def test_selection_output_write_once_and_lock_tamper(monkeypatch, tmp_path):
    goals, source = source_audit()
    by_id = {g["record_id"]: g for g in goals}
    report = {"observations_sha256": "frozen-bytes",
              "source": {"source_manifest_sha256": source["source_manifest_sha256"]}}
    monkeypatch.setattr(b, "_archive", lambda folder: (by_id, _paired_archive(by_id), report))
    monkeypatch.setattr(b, "_private_target", lambda path: Path(path))
    archive = tmp_path / "archive"
    archive.mkdir()
    (archive / "FINAL_REPORT.json").write_text(json.dumps(report))
    selection = tmp_path / "selection"
    lock = b.prepare(archive, selection, random_per_intent=2, error_per_intent=1)
    assert lock["real_task_validation"] is False
    selected, locked = b.load_selection(selection, by_id, report)
    assert len(selected) == lock["family_count"]
    assert len({x["family_id"] for x in selected}) == len(selected)
    with pytest.raises(FileExistsError):
        b.prepare(archive, selection)
    (selection / "SELECTION.jsonl").write_text(
        (selection / "SELECTION.jsonl").read_text() + " \n"
    )
    with pytest.raises(ValueError, match="source-locked"):
        b.load_selection(selection, by_id, report)
