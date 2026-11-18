"""Synthetic misrouting must be reported, never silently accepted as verifier training."""
import json
from pathlib import Path
from types import SimpleNamespace

from scripts.calibration_lab_suites import write_suite
from scripts.calibration_lab import replay, load_jsonl


def test_negative_command_wrongly_parsed_as_copy_is_flagged(tmp_path):
    dataset = tmp_path / "suite"
    write_suite(dataset, "balanced", seed=17)
    original = load_jsonl(dataset / "cases.jsonl")
    imported = []
    unsafe = None
    for case in original:
        pred = {"id": case["id"], "producer": "real_model", "asr_text": case["text"],
                "intent": case["intent"], "slots": case["slots"]}
        if case["intent"] == "NO_ACTION" and case["text"].startswith("Do not copy "):
            pred["intent"] = "COPY_FILE"
            pred["slots"] = [
                {"role": "SOURCE", "value": "report_000.pdf"},
                {"role": "DESTINATION", "value": "Archive_000"},
            ]
            # Only the first family is needed to verify unsafe-routing detection.
            # Both slot strings are spans of this negated transcript.
            unsafe = case["id"]
        imported.append(pred)
    assert unsafe is not None
    prediction_file = tmp_path / "predictions.jsonl"
    prediction_file.write_text("".join(json.dumps(r) + "\n" for r in imported),
                               encoding="utf-8")
    result = replay(SimpleNamespace(
        cases=dataset / "cases.jsonl", registry=dataset / "registry.json",
        predictions=prediction_file, repeat=1, include_text=False,
        out=tmp_path / "report"))
    assert result["wrong_action_candidates"] >= 1
    assert result["deployment_false_accept_rate"] is None
    assert result["real_speech_evaluation"] is False
    rows = load_jsonl(tmp_path / "report" / "observations.jsonl")
    row = next(r for r in rows if r["id"] == unsafe)
    assert row["wrong_action_candidate"] is True
    assert row["execution_authorized"] is False
    assert row["task_label_fixture_only"] in (0, None)
    assert (tmp_path / "report" / "error_cases.csv").exists()
    assert result["per_split"]["holdout"]["count"] > 0
    assert result["per_scenario"]["ordinary"]["count"] > 0
