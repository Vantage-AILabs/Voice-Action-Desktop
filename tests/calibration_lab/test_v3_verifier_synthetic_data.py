"""Regression of full synthetic dual-head data: real 6,080 source pairs, no torch/GPU."""
import json
from pathlib import Path

import pytest

from scripts import v3_verifier_synthetic_data as data
from scripts import v3_verifier_synthetic_train as training
from scripts.v3_synthetic_auto import SOURCE, source_audit, synthetic_registry


def test_full_source_ysem_ytask_oracle_and_no_goal_feature_leakage():
    goals, _ = source_audit()
    pairs = [json.loads(x) for x in (SOURCE / "semantic_pairs.jsonl").read_text(
        encoding="utf-8").splitlines() if x.strip()]
    assert len(pairs) == 6080
    registry = synthetic_registry(goals)
    rows = list(data.make_rows(goals, pairs, registry))
    assert len(rows) == 6080
    assert sum(r["y_sem"] == 1 for r in rows) == 3040
    assert sum(r["y_sem"] == 0 for r in rows) == 3040
    assert all(r["human_reviewed"] is False for r in rows)
    assert all(r["calibration_eligible"] is False for r in rows)
    assert all(r["model_observation"] is False for r in rows)
    assert all(len(r["features"]) == 24 for r in rows)
    assert all("original_goal" not in r and "offline_original_goal" not in r
               and "reference_text_variants" not in r for r in rows)
    assert {r["split"] for r in rows} == set(data.EXPECTED_SPLITS)
    labelled = [r["y_task"] for r in rows if r["y_task"] is not None]
    assert 0 in labelled and 1 in labelled
    find_rows = [r for r in rows if r["candidate_text"].find('"intent":"FIND_FILE"') != -1
                 and r["y_sem"] == 1]
    assert find_rows and all(row["y_task"] is None for row in find_rows)
    assert any(row["task_proxy_reason"] == "wrong_intent_against_programmatic_goal"
               and row["y_task"] == 0 for row in rows)


def test_train_model_data_written_once_hashes_and_mask_semantics(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "_private_target", lambda path: Path(path))
    folder = tmp_path / "all_data"
    manifest = data.build(folder)
    assert manifest["training_candidate_rows"] == 6080
    assert manifest["deployment_calibration_allowed"] is False
    assert manifest["human_original_goals"] == 0
    assert set(manifest["files"]) == {name + ".jsonl" for name in data.EXPECTED_SPLITS}
    train_manifest, groups = training.read_data(folder)
    assert train_manifest["source_manifest_sha256"] == manifest["source_manifest_sha256"]
    assert sum(len(s) for s in groups.values()) == 6080
    assert len(groups["verifier_fit"]) == 2560
    assert len(groups["model_select"]) == 640
    assert len(groups["final_test"]) == 480
    assert any(row["y_task"] is None for row in groups["verifier_fit"])
    with pytest.raises(FileExistsError):
        data.build(folder)
    with (folder / "model_select.jsonl").open("a", encoding="utf-8") as handle:
        handle.write("{}\n")
    with pytest.raises(ValueError, match="digest mismatch"):
        training.read_data(folder)


def test_candidate_features_never_contain_hidden_original_goal():
    goals, _ = source_audit()
    registry = synthetic_registry(goals)
    sample = {"candidate_intent": "COPY_FILE",
              "candidate_slots": [
                  {"slot_type": "SOURCE", "value": "some_unapproved_file.txt"},
                  {"slot_type": "DESTINATION", "value": "some_unapproved_folder"}]}
    argument, features, slots, status = data._derive_candidate(sample, registry)
    assert argument == {"source_id": None, "destination_id": None}
    assert features["source_exists"] == 0.0
    assert features["destination_exists"] == 0.0
    assert status == "unresolved_fictional_entity"
    assert data._task_proxy(sample, {"offline_original_goal": {
        "intent": "COPY_FILE", "slots": sample["candidate_slots"]}},
        registry, (argument, features, slots, status))[0] is None


def test_malformed_missing_task_label_is_not_failure():
    goals, _ = source_audit()
    registry = synthetic_registry(goals)
    pair = {"candidate_intent": "COPY_FILE", "candidate_slots": [
        {"slot_type": "SOURCE", "value": "abc.txt"}]}
    candidate = data._derive_candidate(pair, registry)
    assert candidate[3] == "malformed_or_incomplete_candidate"
    label, reason = data._task_proxy(pair, {"offline_original_goal": {
        "intent": "COPY_FILE", "slots": []}}, registry, candidate)
    assert label is None and reason == "incomplete_synthetic_candidate"


def test_head_metrics_expected_counts_and_no_unknown_in_accuracy():
    metrics = training._head_metrics([1, 0], [10., -10.])
    assert metrics["count"] == 2
    assert metrics["positive"] == metrics["negative"] == 1
    assert metrics["accuracy_threshold_0_5"] == 1
    assert metrics["bce"] < 0.001
    assert training._head_metrics([], [])["bce"] is None
