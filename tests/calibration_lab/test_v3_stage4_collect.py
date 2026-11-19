"""Stage-4 local collector regression. Mocked models => NO genuine labels/accuracy claim."""
import json
from pathlib import Path

import pytest

from scripts.v3_stage4_collect import capture, infer, _release_lock, _workspace, _snapshot_sha


def _config(tmp_path):
    model = tmp_path / "distilbert"
    (model / "model").mkdir(parents=True)
    (model / "model" / "model.pt").write_bytes(b"test-only-model-weights-not-real")
    (model / "portable_inference.py").write_text("# test only\n", encoding="utf-8")
    return {
        "roots": [],
        "apps": {
            "workspace_version": "ignored",
            "entities": [
                {"entity_id": "approved-app-calc", "entity_type": "app",
                 "name": "Calculator", "aliases": ["calculator"],
                 "canonical_location": "test-only://calculator", "active": True}
            ],
        },
        "models": {"distilbert": {"path": str(model), "device": "cpu"}},
    }


def _goals_input():
    return iter([
        "Open Calculator",
        "OPEN_APP",
        "verifier_reserve",
        "independent-calculator-case-family",
        "operator authored own disposable test",
        "calc",  # select approved registry by name
        "1",     # explicit choice
        "Calculator launches",
    ])


class _FakeBackend:
    def predict(self, text):
        assert text == "Open Calculator"
        return {"intent": "OPEN_APP", "slots": [{"role": "APP", "value": "Calculator"}]}


class _BrokenBackend:
    def predict(self, text):
        return "not parseable JSON"


class _FakeModels:
    last_cls = _FakeBackend

    def __init__(self):
        self.loaded = {}

    def load(self, component, spec):
        self.loaded[component] = self.last_cls()

    def unload(self):
        self.loaded.clear()


def test_stage4_local_capture_explicit_approved_target_before_inference(tmp_path):
    conf = _config(tmp_path)
    answers = _goals_input()
    output = []
    target = tmp_path / "my-pilot"
    result = capture(conf, target, max_cases=1, input_fn=lambda _: next(answers),
                     output_fn=output.append)
    assert result["captured"] == 1 and result["inference_executed"] is False
    manifest = json.loads((target / "frozen" / "manifest.json").read_text(encoding="utf-8"))
    goal = json.loads((target / "frozen" / "goals.jsonl").read_text(encoding="utf-8"))
    assert goal["original_goal"]["arguments"] == {"app_id": "approved-app-calc"}
    assert goal["workspace_version"] == _workspace(conf).registry.workspace_version
    assert goal["workspace_snapshot_id"] == _snapshot_sha(_workspace(conf))
    assert manifest["original_goals_sha256"] == result["frozen_goal_sha256"]
    assert not (target / "real_responses.jsonl").exists()
    with pytest.raises(FileExistsError):
        capture(conf, target, max_cases=1, input_fn=lambda _: "x")


def test_stage4_run_frozen_mocked_local_model_creates_blind_queues(tmp_path):
    conf = _config(tmp_path)
    target = tmp_path / "pilot"
    capture(conf, target, max_cases=1, input_fn=lambda _: next(answers),
            output_fn=lambda _: None) if (answers := _goals_input()) else None
    result = infer(conf, target / "frozen", target / "inference",
                   backends=("distilbert",), model_factory=_FakeModels,
                   output_fn=lambda _: None)
    assert result["successful_proposals"] == 1
    assert result["ineligible_missing_proposals"] == 0
    assert result["real_speech_evaluated"] is False
    assert result["os_mutations_performed"] == 0
    assert result["calibration_eligible"] is False
    response = json.loads((target / "inference" / "real_responses.jsonl").read_text(encoding="utf-8"))
    obs = response["response"]["observation"]
    assert obs["nlu_result"]["backend"] == "distilbert_t36"
    assert obs["action_proposal"]["arguments"]["app_id"] == "approved-app-calc"
    assert obs["execution_authorized"] is False
    assert response["model_checksums"]["nlu_model_sha256"]
    sem = json.loads((target / "inference" / "review_queues" /
                      "semantic_review_queue.jsonl").read_text(encoding="utf-8"))
    task = json.loads((target / "inference" / "review_queues" /
                       "task_review_queue.jsonl").read_text(encoding="utf-8"))
    assert "original_goal" not in sem and "reference_text" not in sem
    assert task["original_goal"]["arguments"]["app_id"] == "approved-app-calc"
    assert sem["y_sem"] is None and task["y_task"] is None
    assert not sem["calibration_eligible"] and not task["calibration_eligible"]
    with pytest.raises(FileExistsError):
        infer(conf, target / "frozen", target / "inference",
              backends=("distilbert",), model_factory=_FakeModels)


def test_stage4_collector_fail_closed_if_workspace_drifts_after_freeze(tmp_path):
    conf = _config(tmp_path)
    answers = _goals_input()
    target = tmp_path / "pilot"
    capture(conf, target, max_cases=1, input_fn=lambda _: next(answers),
            output_fn=lambda _: None)
    conf["apps"]["entities"][0]["name"] = "Changed Calculator"
    with pytest.raises(ValueError, match="drift"):
        infer(conf, target / "frozen", target / "no-inference",
              backends=("distilbert",), model_factory=_FakeModels)
    assert not (target / "no-inference").exists()


def test_stage4_collector_retains_missing_model_proposals_without_gold_claim(tmp_path):
    conf = _config(tmp_path)
    answers = _goals_input()
    target = tmp_path / "pilot"
    capture(conf, target, max_cases=1, input_fn=lambda _: next(answers),
            output_fn=lambda _: None)
    class BrokenModels(_FakeModels):
        last_cls = _BrokenBackend
    result = infer(conf, target / "frozen", target / "errors",
                   backends=("distilbert",), model_factory=BrokenModels,
                   output_fn=lambda _: None)
    assert result["successful_proposals"] == 0
    assert result["ineligible_missing_proposals"] == 1
    assert "review_queues" not in result
    errors = json.loads((target / "errors" / "ineligible_cases.jsonl").read_text(encoding="utf-8"))
    assert errors["reason"] == "no_complete_genuine_upstream_proposal"
    assert result["os_mutations_performed"] == 0


def test_stage4_collector_rejects_missing_or_unhashed_model_release(tmp_path):
    conf = _config(tmp_path)
    with pytest.raises(ValueError, match="Qwen base model folder missing"):
        _release_lock("qwen", {"path": str(tmp_path / "distilbert")})
    file = tmp_path / "distilbert" / "model" / "model.pt"
    file.unlink()
    with pytest.raises(ValueError, match="Incomplete distilbert release"):
        _release_lock("distilbert", conf["models"]["distilbert"])


def test_stage4_capture_does_not_infer_entity_from_name(tmp_path):
    conf = _config(tmp_path)
    answers = iter(["Open Calculator", "OPEN_APP", "verifier_reserve",
                    "family-1", "operator owns text", "calc", "99"])
    with pytest.raises(ValueError, match="Invalid entity selection"):
        capture(conf, tmp_path / "failed", max_cases=1,
                input_fn=lambda _: next(answers), output_fn=lambda _: None)
    assert not (tmp_path / "failed").exists()
