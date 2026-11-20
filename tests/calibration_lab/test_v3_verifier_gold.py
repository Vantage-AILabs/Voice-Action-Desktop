"""Stage-4 offline gold-intake tests: no model weights, no genuine human labels."""
import json
from pathlib import Path

import pytest

from scripts.v3_verifier_gold import (
    freeze_goals, load_frozen, prepare_reviews, review_audit, validate_goals,
)


def _write_jsonl(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(x) + "\n" for x in rows), encoding="utf-8")
    return path


def _goal(case="c01", split="verifier_reserve"):
    return {
        "case_id": case,
        "family_id": "family-" + case,
        "split": split,
        "profile": "desktop",
        "provenance": "human_desktop_text",
        "captured_before_prediction": True,
        "source_license_or_consent": "project team independently authored",
        "source_version": "research-intake-v1",
        "workspace_version": "workspace-test-1",
        "workspace_snapshot_id": "snapshot-id-no-real-files",
        "reference_text": "Open the approved calculator " + case,
        "original_goal": {
            "intent": "OPEN_APP",
            "arguments": {"app_id": "app-calculator"},
            "expected_postcondition": "Calculator window available",
        },
        "audio_ref": None,
    }


def _response(case="c01", backend="qwen_4b_qlora"):
    return {
        "case_id": case,
        "producer_kind": "local_real_model_inference",
        "model_checksums": {
            "nlu_model_sha256": "a" * 64,
            "resolver_sha256": "b" * 64,
        },
        "response": {
            "observation": {
                "asr_result": {"status": "ok", "recognized_text": "open calculator"},
                "nlu_result": {
                    "request_id": "real-" + case,
                    "backend": backend,
                    "text": "open calculator",
                    "fallback_used": False,
                    "backend_attempts": [{"backend": backend, "status": "ok"}],
                },
                "action_proposal": {
                    "request_id": "real-" + case,
                    "workspace_version": "workspace-test-1",
                    "intent": "OPEN_APP",
                    "arguments": {"app_id": "app-calculator"},
                    "resolution_status": "complete",
                },
            }
        },
    }


@pytest.fixture
def frozen(tmp_path):
    goals = _write_jsonl(tmp_path / "goals.jsonl", [_goal()])
    root = tmp_path / "frozen"
    freeze_goals(goals, root)
    return root


@pytest.fixture
def queues(tmp_path, frozen):
    responses = _write_jsonl(tmp_path / "responses.jsonl", [_response()])
    root = tmp_path / "queues"
    prepare_reviews(frozen, responses, root)
    return root


def test_stage4_freezes_pre_prediction_goals_and_refuses_overwrite(tmp_path):
    goals = _write_jsonl(tmp_path / "source.jsonl", [
        _goal("one", "verifier_reserve"),
        _goal("two", "held_out_test"),
    ])
    root = tmp_path / "freeze"
    manifest = freeze_goals(goals, root)
    assert manifest["rows"] == 2
    assert manifest["verified_prediction_chronology"] is False
    assert manifest["deployment_calibration_allowed"] is False
    assert load_frozen(root)[0]["one"]["original_goal"]["intent"] == "OPEN_APP"
    with pytest.raises(FileExistsError):
        freeze_goals(goals, root)
    (root / "goals.jsonl").write_text("tampered\n", encoding="utf-8")
    with pytest.raises(ValueError, match="changed"):
        load_frozen(root)


@pytest.mark.parametrize("bad", [
    {"provenance": "synthetic_proxy"},
    {"captured_before_prediction": False},
    {"profile": "slurp"},
    {"source_license_or_consent": ""},
    {"original_goal": {"intent": "OPEN_APP"}},
])
def test_stage4_rejects_untrusted_or_incomplete_original_goals(bad):
    with pytest.raises(ValueError):
        validate_goals([{**_goal(), **bad}])


@pytest.mark.parametrize("field,collision", [
    ("family_id", "family-shared"),
    ("reference_text", "same original sentence"),
    ("workspace_family_id", "same-layout-group"),
    ("speaker_group_id", "same-speaker-group"),
    ("generator_template_group", "same-template"),
])
def test_stage4_rejects_global_group_leakage(field, collision):
    one = _goal("one", "verifier_reserve")
    two = _goal("two", "held_out_test")
    one[field] = collision
    two[field] = collision
    with pytest.raises(ValueError, match="Split leakage"):
        validate_goals([one, two])


def test_stage4_requires_consent_for_speech():
    row = _goal()
    row["provenance"] = "consented_desktop_speech"
    with pytest.raises(ValueError, match="consent_record_id"):
        validate_goals([row])
    row["consent_record_id"] = "consent-pseudonym-only"
    row["speaker_group_id"] = "speaker-pseudonym-only"
    validate_goals([row])


def test_stage4_blind_semantic_review_keeps_original_goal_off_screen(queues):
    manifest = json.loads((queues / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["pairs"] == 1
    assert manifest["deployment_calibration_allowed"] is False
    sem = json.loads((queues / "semantic_review_queue.jsonl").read_text(encoding="utf-8"))
    task = json.loads((queues / "task_review_queue.jsonl").read_text(encoding="utf-8"))
    assert "original_goal" not in sem
    assert "reference_text" not in sem
    assert task["original_goal"]["arguments"] == {"app_id": "app-calculator"}
    assert sem["y_sem"] is None and task["y_task"] is None
    assert not sem["calibration_eligible"] and not task["calibration_eligible"]
    assert task["model_checksums"]["nlu_model_sha256"] == "a" * 64


@pytest.mark.parametrize("fault", [
    "synthetic",
    "no_inference",
    "fallback",
    "unverified_model",
    "workspace",
    "duplicate",
])
def test_stage4_blocks_ineligible_or_duplicate_producer_results(tmp_path, frozen, fault):
    value = _response()
    if fault == "synthetic":
        value["producer_kind"] = "synthetic_fixture"
    elif fault == "no_inference":
        value["response"]["observation"]["nlu_result"]["backend_attempts"] = []
    elif fault == "fallback":
        value["response"]["observation"]["nlu_result"]["fallback_used"] = True
    elif fault == "unverified_model":
        value["model_checksums"]["nlu_model_sha256"] = "not-a-model-hash"
    elif fault == "workspace":
        value["response"]["observation"]["action_proposal"]["workspace_version"] = "wrong"
    rows = [value, value] if fault == "duplicate" else [value]
    source = _write_jsonl(tmp_path / "r.jsonl", rows)
    with pytest.raises(ValueError):
        prepare_reviews(frozen, source, tmp_path / "out")


def _reviews():
    return [
        {"pair_id": "c01::qwen_4b_qlora", "head": "sem", "label": 1,
         "reviewer_id": "reviewer-A", "reason": "intent and app match observed text"},
        {"pair_id": "c01::qwen_4b_qlora", "head": "sem", "label": 1,
         "reviewer_id": "reviewer-B", "reason": "independent agreement on transcript"},
        {"pair_id": "c01::qwen_4b_qlora", "head": "task", "label": 0,
         "reviewer_id": "reviewer-A", "reason": "task target mismatch"},
        {"pair_id": "c01::qwen_4b_qlora", "head": "task", "label": 1,
         "reviewer_id": "reviewer-B", "reason": "independent original task match"},
    ]


def test_stage4_disagreement_requires_explicit_adjudication(queues, tmp_path):
    source = _write_jsonl(tmp_path / "review_votes.jsonl", _reviews())
    output = tmp_path / "audit.json"
    report = review_audit(queues, source, output)
    assert report["states"]["agreed_dual_review"] == 1
    assert report["states"]["disputed_unresolved"] == 1
    assert report["task_head_supported"] is False
    assert report["deployment_calibration_allowed"] is False
    assert [x for x in report["labelled_review_rows"] if x["head"] == "task"][0]["label"] is None
    assert "open calculator" not in output.read_text(encoding="utf-8")
    with pytest.raises(FileExistsError):
        review_audit(queues, source, output)


def test_stage4_third_party_adjudication_never_auto_calibrates(queues, tmp_path):
    rows = _reviews() + [{
        "pair_id": "c01::qwen_4b_qlora", "head": "task", "label": 1,
        "reviewer_id": "reviewer-C", "reason": "reviewed original goal independently",
        "adjudication": True,
    }]
    source = _write_jsonl(tmp_path / "review_votes.jsonl", rows)
    report = review_audit(queues, source, tmp_path / "summary.json")
    assert report["states"]["third_party_adjudicated"] == 1
    task = next(x for x in report["labelled_review_rows"] if x["head"] == "task")
    assert task["label"] == 1 and task["calibration_eligible"] is False


def test_stage4_rejects_bad_review_label_and_reviewer_collision(queues, tmp_path):
    rows = _reviews()
    rows[0]["label"] = None
    source = _write_jsonl(tmp_path / "bad.jsonl", rows)
    with pytest.raises(ValueError, match="unreviewed"):
        review_audit(queues, source, tmp_path / "output.json")
    rows[0]["label"] = 1
    rows[1]["reviewer_id"] = rows[0]["reviewer_id"]
    source = _write_jsonl(tmp_path / "duplicate.jsonl", rows)
    with pytest.raises(ValueError, match="twice"):
        review_audit(queues, source, tmp_path / "output2.json")


def test_stage4_detects_queue_tamper_and_refuses_label_injection(queues, tmp_path):
    p = queues / "semantic_review_queue.jsonl"
    p.write_text(p.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    source = _write_jsonl(tmp_path / "reviews.jsonl", _reviews())
    with pytest.raises(ValueError, match="changed"):
        review_audit(queues, source, tmp_path / "out.json")


def test_stage4_voice_rows_need_whisper_asr_evidence(tmp_path):
    row = _goal()
    row["provenance"] = "consented_desktop_speech"
    row["consent_record_id"] = "consented"
    row["speaker_group_id"] = "speaker-g01"
    frozen = tmp_path / "frozen"
    freeze_goals(_write_jsonl(tmp_path / "goals.jsonl", [row]), frozen)
    response = _response()
    response["response"]["observation"]["asr_result"]["asr_producer"] = "desktop-manual-text"
    source = _write_jsonl(tmp_path / "response.jsonl", [response])
    with pytest.raises(ValueError, match="Whisper"):
        prepare_reviews(frozen, source, tmp_path / "queue")


def test_stage4_prepared_response_must_join_frozen_goal_case_id(tmp_path, frozen):
    r = _response(case="unknown")
    source = _write_jsonl(tmp_path / "unknown.jsonl", [r])
    with pytest.raises(ValueError, match="no independently frozen"):
        prepare_reviews(frozen, source, tmp_path / "queue")
