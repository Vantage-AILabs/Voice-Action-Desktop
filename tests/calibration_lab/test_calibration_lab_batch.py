"""One-click batched desktop-free run: reporting, opt-in and safety checks."""
import json
from pathlib import Path
from types import SimpleNamespace

from scripts.calibration_lab_batch import batch


def test_one_click_batch_runs_without_model_weights_or_manual_approvals(tmp_path):
    result = batch(SimpleNamespace(
        config=tmp_path / "missing-local-config.json",
        out_root=tmp_path / "runs", repeat=2))
    assert result["execution_authorized"] is False
    assert result["fixture_replay"]["status"] == "completed"
    assert result["fixture_replay"]["observations"] == 36
    assert result["local_nlu"]["qwen"]["status"] == "not_enabled"
    assert result["local_nlu"]["distilbert"]["status"] == "not_enabled"
    assert result["verifier_calibration"] == "not_requested"
    files = list((tmp_path / "runs").glob("*/BATCH_SUMMARY.json"))
    assert len(files) == 1
    saved = json.loads(files[0].read_text(encoding="utf-8"))
    assert saved["execution_authorized"] is False
    assert saved["os_mutations_performed"] == 0
    assert (files[0].parent / "fixture" / "observations.csv").exists()
    assert (files[0].parent / "BATCH_REPORT.md").exists()


def test_one_click_refuses_untrusted_score_calibration_but_keeps_report(tmp_path):
    bogus_scores = tmp_path / "scores.jsonl"
    bogus_scores.write_text(json.dumps({
        "request_id": "r1", "head": "q_task", "family_id": "f1",
        "split": "fit", "provenance": "synthetic",
        "approval_basis": "independent_human_gold",
        "model_fingerprint": "sha256-example-model-fingerprint",
        "logit": 1.0, "label": 1
    }) + "\n", encoding="utf-8")
    conf = {
        "schema_version": "calibration-lab-local-1",
        "nlu": {},
        "verifier_calibration": {
            "enabled": True, "scored_jsonl": str(bogus_scores)},
    }
    config_path = tmp_path / "local.json"
    config_path.write_text(json.dumps(conf), encoding="utf-8")
    result = batch(SimpleNamespace(config=config_path,
                                   out_root=tmp_path / "runs", repeat=1))
    assert result["verifier_calibration"]["status"] == "blocked"
    assert result["verifier_calibration"]["error_type"] == "ValueError"
    assert result["fixture_replay"]["status"] == "completed"
    assert result["execution_authorized"] is False
    assert result["local_nlu"]["qwen"]["status"] == "not_enabled"
