"""Full Synthetic V2 intake regression; mocked model predictions are TEST FIXTURES."""
from pathlib import Path
import json

import pytest

from scripts import v3_synthetic_auto as app


def test_full_1520_goals_6080_pairs_hash_and_source_domain():
    goals, report = app.source_audit()
    assert len(goals) == 1520
    assert report["original_goals"] == 1520
    assert report["model_text_inputs_per_backend"] == 3040
    assert report["semantic_contrasts"] == 6080
    assert report["scripted_dialogue_cases"] == 360
    assert report["semantic_contrast_positives"] == 3040
    assert report["human_original_goals"] == 0
    assert report["genuine_human_task_gold"] == 0
    assert report["live_q_task_supported"] is False
    registry = app.synthetic_registry(goals)
    assert len(registry.records) > 100
    assert all(r["canonical_location"].startswith("synthetic://") for r in registry.records)


def _fixtures():
    goals, _ = app.source_audit()
    seen = set()
    selected = []
    for goal in goals:
        intent = goal["offline_original_goal"]["intent"]
        if intent not in seen:
            selected.append(goal)
            seen.add(intent)
    assert len(selected) == 8
    return selected


class _DictParser:
    def __init__(self, mapping):
        self.mapping = mapping

    def predict(self, text):
        return self.mapping[text]


class _FakeModels:
    def __init__(self, mapping):
        self.loaded = {}
        self.mapping = mapping

    def load(self, name, spec):
        self.loaded[name] = _DictParser(self.mapping)

    def unload(self):
        self.loaded.clear()


def _run_mock(goals, tmp_path, monkeypatch, *, backends=("qwen", "distilbert")):
    mapping = {}
    for goal in goals:
        intent = goal["offline_original_goal"]["intent"]
        slots = [{"role": slot["slot_type"], "value": slot["value"]}
                 for slot in goal["offline_original_goal"]["slots"]]
        for text in goal["reference_text_variants"]:
            mapping[text] = {"intent": intent, "slots": slots}
    fake_report = {
        "original_goals": len(goals),
        "model_text_inputs_per_backend": 2 * len(goals),
        "human_original_goals": 0,
        "source_domain": "generated_desktop_v2_text_only",
    }
    monkeypatch.setattr(app, "source_audit", lambda _: (goals, fake_report))
    monkeypatch.setattr(app, "_release_lock", lambda name, spec: {
        "model_release_manifest_sha256": "a" * 64, "files": [],
        "full_qwen_base_weights_hashed": name == "qwen"})
    monkeypatch.setattr(app, "_private_target", lambda p: Path(p))
    config = {"models": {"qwen": {"path": "fake-qwen"},
                         "distilbert": {"path": "fake-t36"}}}
    return config, lambda: _FakeModels(mapping), tmp_path / "full-synthetic"


def test_full_synthetic_selected_models_are_safe_and_not_human_gold(tmp_path, monkeypatch):
    goals = _fixtures()
    config, factory, output = _run_mock(goals, tmp_path, monkeypatch)
    result = app.run_full(config, tmp_path, output, model_factory=factory,
                          output_fn=lambda _: None)
    assert result["all_requested_cases_completed"] is True
    assert result["observations"] == 32  # 8 goals x 2 variants x 2 backend
    assert result["os_mutations_performed"] == 0
    assert result["independently_reviewed_y_task"] == 0
    assert result["calibration_eligible"] is False
    for backend in ("qwen", "distilbert"):
        metric = result["metrics"][backend]
        assert metric["expected_total"] == 16
        assert metric["synthetic_intent_exact"] == 16
        assert metric["synthetic_slots_exact"] == 16
        assert metric["wrong_executable_candidate_on_synthetic_nonaction"] == 0
    rows = app._jsonl(output / "observations.jsonl")
    assert all(row["human_reviewed"] is False and row["q_task"] is None
               and row["execution_authorized"] is False for row in rows)
    with pytest.raises(FileExistsError):
        app.run_full(config, tmp_path, output, model_factory=factory,
                     output_fn=lambda _: None)


def test_incomplete_run_can_resume_without_repeating_existing_inputs(tmp_path, monkeypatch):
    goals = _fixtures()
    config, factory, output = _run_mock(goals, tmp_path, monkeypatch,
                                         backends=("distilbert",))
    mapping = factory().mapping
    class FailsOnce(_DictParser):
        attempts = 0
        def predict(self, text):
            FailsOnce.attempts += 1
            if FailsOnce.attempts == 7:
                raise KeyboardInterrupt("simulated interruption")
            return super().predict(text)

    class InterruptedModels(_FakeModels):
        def load(self, name, spec):
            self.loaded[name] = FailsOnce(mapping)

    with pytest.raises(KeyboardInterrupt):
        app.run_full(config, tmp_path, output, backends=("distilbert",),
                     model_factory=lambda: InterruptedModels(mapping),
                     output_fn=lambda _: None)
    partial = app._jsonl(output / "observations.jsonl")
    assert len(partial) == 6
    assert not (output / "FINAL_REPORT.json").exists()
    report = app.run_full(config, tmp_path, output, backends=("distilbert",),
                          model_factory=factory, resume=True,
                          output_fn=lambda _: None)
    assert report["observations"] == 16
    rows = app._jsonl(output / "observations.jsonl")
    assert len({r["case_key"] for r in rows}) == len(rows) == 16
    assert report["os_mutations_performed"] == 0
    with pytest.raises(FileExistsError):
        app.run_full(config, tmp_path, output, backends=("distilbert",),
                     model_factory=factory, resume=True, output_fn=lambda _: None)


def test_synthetic_source_is_never_eligible_for_deployment_proxies(tmp_path):
    assert app._expected(_fixtures()[-2], None, app.synthetic_registry(_fixtures())) is False
    with pytest.raises(ValueError, match="unique"):
        app.run_full({}, tmp_path, tmp_path / "test", backends=("qwen", "qwen"))


def test_observation_import_rejects_injected_human_task_gold(tmp_path):
    output = tmp_path / "observations.jsonl"
    output.write_text(json.dumps({
        "case_key": "qwen|synthetic|0", "y_task": 1,
        "calibration_eligible": True}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="cannot be promoted"):
        app._validate_observations(output, {"qwen|synthetic|0"})


def test_missing_dataset_hash_and_reused_ids_fail_closed(tmp_path):
    goals, _ = app.source_audit()
    tampered = tmp_path / "src"
    tampered.mkdir()
    original = app.SOURCE
    for name in ("manifest.json", *app.EXPECTED_COUNTS):
        (tampered / name).write_bytes((original / name).read_bytes())
    file = tampered / "original_goals.jsonl"
    file.write_bytes(file.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="digest mismatch"):
        app.source_audit(tampered)


def test_git_windows_crlf_checkout_matches_original_lf_source_sha(tmp_path):
    checkout = tmp_path / "windows_checkout"
    checkout.mkdir()
    (checkout / "manifest.json").write_bytes((app.SOURCE / "manifest.json").read_bytes())
    for name in app.EXPECTED_COUNTS:
        # Normalize the CURRENT checkout first; Git Windows may already have CRLF.
        original = (app.SOURCE / name).read_bytes().replace(b"\r\n", b"\n")
        # Emulate a Windows Git checkout from canonical LF source exactly once.
        (checkout / name).write_bytes(original.replace(b"\n", b"\r\n"))
    goals, stats = app.source_audit(checkout)
    assert len(goals) == 1520
    assert stats["human_original_goals"] == 0
    # Changing actual JSON is still detected, even when CRLF is normalized.
    path = checkout / "original_goals.jsonl"
    data = path.read_bytes()
    path.write_bytes(data.replace(b"OPEN_APP", b"OPEN_APP_CHANGED", 1))
    with pytest.raises(ValueError, match="digest mismatch"):
        app.source_audit(checkout)
