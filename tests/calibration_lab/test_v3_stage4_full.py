"""Complete Stage-4 batch tests; all CSV lines, models and judgments are TEST FIXTURES."""
import csv
import json
from pathlib import Path

import pytest

from scripts import v3_stage4_full as full
from scripts.v3_stage4_support import summarize_audit


def _configuration(tmp_path):
    root = tmp_path / "approved_disposable"
    root.mkdir()
    (root / "source_note.txt").write_text("dummy", encoding="utf-8")
    (root / "Archive").mkdir()
    return {
        "roots": [str(root)],
        "apps": {"entities": [
            {"entity_id": "approved-app-calc", "entity_type": "app",
             "name": "Calculator", "aliases": ["calculator"], "active": True}]},
        "models": {},
    }


def _all_intents(tmp_path, config):
    ws = full._workspace(config)
    ids = {}
    for item in ws.registry.records:
        if item["entity_type"] == "file":
            ids["source_id"] = item["entity_id"]
        elif item["entity_type"] == "folder" and item["name"] == "Archive":
            ids["destination_id"] = item["entity_id"]
    assert set(ids) == {"source_id", "destination_id"}
    cases = {
        "OPEN_APP": {"app_id": "approved-app-calc"},
        "FIND_FILE": {"query": "source_note.txt"},
        "CREATE_FOLDER": {"destination_id": ids["destination_id"], "new_name": "new-folder"},
        "COPY_FILE": {"source_id": ids["source_id"], "destination_id": ids["destination_id"]},
        "MOVE_FILE": {"source_id": ids["source_id"], "destination_id": ids["destination_id"]},
        "RENAME_FILE": {"source_id": ids["source_id"], "new_name": "renamed.txt"},
        "NO_ACTION": {},
        "OOS": {},
    }
    rows = []
    for i, (intent, args) in enumerate(cases.items()):
        row = {key: "" for key in full.INPUT_COLUMNS}
        row.update({"case_id": f"human-source-{i:04d}", "family_id": f"family-{i:04d}",
                    "intent": intent, "original_text": f"Independent authored {intent} command {i}",
                    "expected_postcondition": f"Check expected result manually for {intent}"})
        row.update(args)
        rows.append(row)
    return rows


def _write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=full.INPUT_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return path


def _load(tmp_path):
    conf = _configuration(tmp_path)
    csv_path = _write_csv(tmp_path / "human.csv", _all_intents(tmp_path, conf))
    return conf, csv_path


def test_full_corpus_no_pilot_cap_all_8_intents_and_source_pin(tmp_path):
    config, src = _load(tmp_path)
    goals, stats = full.parse_full_csv(
        src, config, rights_statement="personally authored by operator",
        source_version="human-v1", split_seed=17)
    assert len(goals) == 8
    assert set(stats["per_intent"]) == set(full.INTENT_FIELDS)
    assert stats["rows"] == 8
    assert stats["actual_human_reviews"] == 0
    assert stats["calibration_eligible"] is False
    assert all(r["workspace_snapshot_id"] == stats["workspace_snapshot_sha256"]
               for r in goals)
    assert all(r["captured_before_prediction"] is True for r in goals)
    assert [r["original_goal"]["resolution_status"] for r in goals
            if r["original_goal"]["intent"] == "NO_ACTION"] == ["no_action"]
    assert [r["original_goal"]["resolution_status"] for r in goals
            if r["original_goal"]["intent"] == "OOS"] == ["out_of_scope"]


def test_full_1000_source_rows_do_not_hit_500_pilot_limit(tmp_path):
    config, src = _load(tmp_path)
    rows = _all_intents(tmp_path, config)
    rows = [
        {**rows[i % len(rows)],
         "case_id": f"real-original-test-fixture-{i:06d}",
         "family_id": f"original-family-{i:06d}",
         "original_text": f"Independently typed fixture utterance {i:06d}"}
        for i in range(1001)
    ]
    _write_csv(src, rows)
    goals, stats = full.parse_full_csv(
        src, config, rights_statement="test-only handwritten fixture",
        source_version="fixtures-1")
    assert len(goals) == 1001
    assert stats["global_groups"] == 1001
    assert all(sum(stats["per_split"].values()) == 1001 for _ in [0])


def test_full_groups_duplicate_text_family_and_speaker_into_single_split(tmp_path):
    config, src = _load(tmp_path)
    rows = _all_intents(tmp_path, config)
    rows[1]["original_text"] = rows[0]["original_text"]
    rows[2]["family_id"] = rows[1]["family_id"]
    rows[3]["speaker_group_id"] = "speaker-shared"
    rows[4]["speaker_group_id"] = "speaker-shared"
    _write_csv(src, rows)
    goals, stats = full.parse_full_csv(
        src, config, rights_statement="team created", source_version="version 1")
    assert goals[0]["split"] == goals[1]["split"] == goals[2]["split"]
    assert goals[3]["split"] == goals[4]["split"]
    assert stats["global_groups"] == 5
    rows[0]["split"] = "verifier_reserve"
    rows[1]["split"] = "held_out_test"
    _write_csv(src, rows)
    with pytest.raises(ValueError, match="crosses explicit splits"):
        full.parse_full_csv(src, config, rights_statement="team created",
                            source_version="version 1")


def test_full_does_not_auto_fill_wrong_model_or_unapproved_entity(tmp_path):
    config, src = _load(tmp_path)
    rows = _all_intents(tmp_path, config)
    rows[0]["app_id"] = "fake-not-approved"
    _write_csv(src, rows)
    with pytest.raises(ValueError, match="approved entity ID"):
        full.parse_full_csv(src, config, rights_statement="human authored",
                            source_version="human-v1")
    rows[0]["app_id"] = "approved-app-calc"
    rows[1]["original_text"] = "x" * 4097
    _write_csv(src, rows)
    with pytest.raises(ValueError, match="NLU input limit"):
        full.parse_full_csv(src, config, rights_statement="human authored",
                            source_version="human-v1")


def test_full_source_can_be_frozen_write_once_and_never_report_labels(tmp_path, monkeypatch):
    config, source = _load(tmp_path)
    monkeypatch.setattr(full, "_private_target", lambda value: Path(value))
    target = tmp_path / "source_frozen"
    result = full.freeze_full_csv(
        source, target, config, rights_statement="human authored", source_version="v3")
    assert result["rows"] == 8
    assert (target / "frozen" / "goals.jsonl").is_file()
    assert (target / "full_corpus_manifest.json").is_file()
    assert not (target / "inference").exists()
    manifest = json.loads((target / "full_corpus_manifest.json").read_text(encoding="utf-8"))
    assert manifest["actual_human_reviews"] == 0
    assert manifest["task_head_supported"] is False
    with pytest.raises(FileExistsError):
        full.freeze_full_csv(source, target, config,
                             rights_statement="human authored", source_version="v3")


def test_full_disallows_tracked_or_out_of_project_files(tmp_path):
    with pytest.raises(ValueError, match="ignored artifacts/local"):
        full._private_target(tmp_path / "public-gold.jsonl")


def _review_report(tmp_path, *, labels=True):
    rows = []
    for backend in ("qwen_4b_qlora", "distilbert_t36"):
        if labels:
            sections = (("verifier_reserve", 100),
                        ("temperature_calibration", 50),
                        ("policy_selection", 50))
            for split, n in sections:
                for label in (0, 1):
                    for i in range(n):
                        rows.append({
                            "case_id": f"{backend}-{split}-{label}-{i}",
                            "pair_id": f"{backend}-{split}-{label}-{i}::{backend}",
                            "head": "task", "backend": backend,
                            "split": split, "label": label,
                            "family_id": f"{backend}-{split}-{label}-{i % 30}",
                            "review_status": "agreed_dual_review",
                        })
    else:
        rows.append({
            "case_id": "sample", "pair_id": "sample::qwen_4b_qlora",
            "head": "task", "backend": "qwen_4b_qlora",
            "split": "verifier_reserve", "label": None,
            "family_id": "not-reviewed-family", "review_status": "disputed_unresolved",
        })
    path = tmp_path / "audit.json"
    path.write_text(json.dumps({
        "schema_version": "v3-stage4-review-audit-1",
        "deployment_calibration_allowed": False,
        "labelled_review_rows": rows,
    }), encoding="utf-8")
    return path


def test_full_arithmetic_task_head_support_per_producer_remains_non_deployable(tmp_path):
    report = full is not None and summarize_audit(_review_report(tmp_path))
    for backend in ("qwen_4b_qlora", "distilbert_t36"):
        assert report["by_backend"][backend]["minimum_task_support_count_gate_met"] is True
        assert report["by_backend"][backend]["deployment_calibration_eligible"] is False
    assert report["stage5_live_task_head_training_approved"] is False


def test_full_unresolved_votes_are_not_negative_examples(tmp_path):
    report = summarize_audit(_review_report(tmp_path, labels=False))
    assert report["by_backend"]["qwen_4b_qlora"]["frozen_reviewed_task_rows"] == 0
    assert report["by_backend"]["qwen_4b_qlora"]["minimum_task_support_count_gate_met"] is False
    assert report["source_head_counts"]["unresolved_task_rows"] == 1
