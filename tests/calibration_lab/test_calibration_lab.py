"""Calibration lab acceptance: no executor, no fake claim of live calibration."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.calibration_lab import (
    INTENTS, audit_scored, calibrate, load_jsonl, replay, validate_cases,
)

CASES = Path("configs/calibration_lab/cases.jsonl")
REGISTRY = Path("configs/calibration_lab/registry.json")


def args(tmp_path, **overrides):
    value = dict(cases=CASES, registry=REGISTRY, predictions=None,
                 repeat=2, include_text=False, out=tmp_path / "report")
    value.update(overrides)
    return SimpleNamespace(**value)


def test_all_eight_intents_replay_without_executor_or_manual_confirm(tmp_path):
    report = replay(args(tmp_path))
    assert report["all_intents_covered"]
    assert len(report["per_intent"]) == 8
    assert report["observations"] == 36
    assert report["mode"] == "offline_fixture_replay"
    assert (tmp_path / "report" / "REPORT.md").exists()
    items = load_jsonl(tmp_path / "report" / "observations.jsonl")
    assert all(row["execution_authorized"] is False for row in items)
    assert all(row["verifier_state"] == "not_invoked" for row in items)
    assert all(row["q_task"] is None for row in items)
    assert all("recognized_text" not in row for row in items)
    assert all(row["status"] == "observed" for row in items)
    assert set(row["gold_intent"] for row in items) == INTENTS
    assert report["wrong_complete_mutations"] == 0
    by_id = {row["id"]: row for row in items}
    assert by_id["copy-loka"]["resolution_status"] == "ambiguous"
    assert by_id["copy-loka"]["dialogue_route"] == "choose"
    assert by_id["copy-loka"]["candidate_count"] == 2
    assert by_id["folder-no-destination"]["policy_reason"] == "destination_required"
    assert by_id["no-action-cancel"]["policy_route"] == "no_action"
    assert by_id["oos-weather"]["policy_route"] == "reject"


def test_duplicate_output_directory_fails_instead_of_erasing_evidence(tmp_path):
    initial = args(tmp_path)
    replay(initial)
    with pytest.raises(FileExistsError):
        replay(initial)


def test_missing_intent_fails_before_creating_outputs(tmp_path):
    cases = load_jsonl(CASES)
    without_oos = [row for row in cases if row["intent"] != "OOS"]
    with pytest.raises(ValueError, match="all eight"):
        validate_cases(without_oos)


def test_imported_model_predictions_are_graphed_but_never_executed(tmp_path):
    rows = load_jsonl(CASES)
    predictions = []
    for row in rows:
        predictions.append({
            "id": row["id"],
            "asr_text": row["text"],
            "intent": "MOVE_FILE" if row["id"] == "copy-report" else row["intent"],
            "slots": row["slots"],
            "producer": "human_replay",
        })
    path = tmp_path / "predictions.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in predictions), encoding="utf-8")
    report = replay(args(tmp_path, out=tmp_path / "with-predictions",
                         repeat=1, predictions=path))
    assert report["mode"] == "imported_prediction_replay"
    assert report["wrong_complete_mutations"] == 1
    result = next(row for row in load_jsonl(tmp_path / "with-predictions" /
                                             "observations.jsonl") if row["id"] == "copy-report")
    assert result["wrong_complete_proposal"] is True
    assert result["execution_authorized"] is False
    assert result["task_label_fixture_only"] == 0


def test_missing_prediction_fails_closed(tmp_path):
    row = load_jsonl(CASES)[0]
    path = tmp_path / "incomplete.jsonl"
    path.write_text(json.dumps({"id": row["id"], "asr_text": row["text"],
                               "producer": "real_model", "intent": row["intent"],
                               "slots": row["slots"]}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Every fixture"):
        replay(args(tmp_path, predictions=path))
    assert not (tmp_path / "report").exists()


def test_synthetic_or_unreviewed_calibration_rows_rejected():
    with pytest.raises(ValueError, match="Synthetic or unreviewed"):
        audit_scored([{"request_id": "r1", "head": "q_task", "family_id": "family1",
                       "split": "fit", "provenance": "synthetic",
                       "approval_basis": "independent_human_gold",
                       "model_fingerprint": "sha256-checkpoint-a",
                       "logit": 0.0, "label": 0}])


def test_family_leakage_calibration_rejected():
    rows = []
    for i, split in enumerate(("fit", "holdout")):
        rows.append({"request_id": f"r{i}", "head": "q_task", "family_id": "same-family",
                     "split": split, "provenance": "real_asr_human_labeled",
                     "approval_basis": "independent_human_gold",
                     "model_fingerprint": "sha256-checkpoint-a", "logit": 0.0, "label": i})
    with pytest.raises(ValueError, match="Family leakage"):
        audit_scored(rows)


def test_insufficient_real_labeled_scores_block_calibration(tmp_path):
    row = {"request_id": "r1", "head": "q_task", "family_id": "family1",
           "split": "fit", "provenance": "real_asr_human_labeled",
           "approval_basis": "independent_human_gold",
           "model_fingerprint": "sha256-checkpoint-a",
           "logit": 0.1, "label": 1}
    path = tmp_path / "scores.jsonl"
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    info = calibrate(SimpleNamespace(scored=path, out=tmp_path / "calibration"))
    assert info["execution_authorized"] is False
    assert info["heads_with_sufficient_claimed_support"] == []
    audit = json.loads((tmp_path / "calibration" / "audit.json").read_text())
    assert audit["calibration"]["q_task"]["status"] == "blocked_insufficient_support"
    assert audit["deployment_validated"] is False
    assert audit["checkpoint_updated"] is False


def test_optional_real_nlu_batch_path_with_stubbed_model(tmp_path, monkeypatch):
    # CI does not download weights; the CLI uses this same interface for
    # explicitly configured local Qwen/T36 releases on the user's Windows PC.
    from scripts.calibration_lab import infer
    import src.nlu.model_backends as backends

    cases = load_jsonl(CASES)
    lookup = {row["text"]: row for row in cases}

    class FakeDistilBERT:
        def __init__(self, path, device="cpu"):
            assert device == "cpu"

        def predict(self, text):
            case = lookup[text]
            return {"intent": case["intent"], "slots": case["slots"]}

    monkeypatch.setattr(backends, "DistilBERTT36Backend", FakeDistilBERT)
    release = tmp_path / "portable"
    release.mkdir()
    report = infer(SimpleNamespace(
        backend="distilbert", model_dir=release, base_model_dir=None,
        device="cpu", cases=CASES, registry=REGISTRY, repeat=1,
        include_text=False, out=tmp_path / "from-local-nlu"))
    assert report["observations"] == len(cases)
    assert (tmp_path / "from-local-nlu" / "local_nlu_predictions.jsonl").exists()
    manifest = json.loads((tmp_path / "from-local-nlu" / "manifest.json").read_text())
    assert manifest["nlu_inference_executed"] is True
    assert manifest["model_scoring_executed"] is False
    assert manifest["asr_inference_executed"] is False
    assert manifest["execution_authorized"] is False
