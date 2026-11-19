"""Synthetic verifier calibration arithmetic / split-gate tests; no torch or weights."""
import hashlib
import json
from pathlib import Path

import pytest

from scripts import v3_verifier_synthetic_calibrate as cal


def test_temperature_fits_binary_proxy_without_treating_null_as_failure():
    x = [6., 5., -6., -5., 2., -2.]
    labels = [1, 1, 0, 0, 1, 0]
    t = cal.fit_temperature(x, labels)
    assert 0.05 <= t <= 20
    assert cal.nll_at_temperature(x, labels, t) <= cal.nll_at_temperature(x, labels, 1.) + 1e-8
    details = cal._metrics(list(zip(x, labels)), t)
    assert details["count"] == 6
    assert details["positive"] == 3
    assert details["negative"] == 3
    assert details["risk_on_selected_synthetic_reference"] is not None
    assert cal._metrics([], t)["count"] == 0


def _fake_completed_release(root):
    root.mkdir()
    weight = root / "model.safetensors"
    weight.write_bytes(b"fixture only; not a trained model")
    sha = hashlib.sha256(weight.read_bytes()).hexdigest()
    files = {}
    for split in cal.SPLITS:
        # one clear positive, one clear negative and one task unknown per split
        rows = [
            {"case_id": f"{split}-one", "family_id": f"{split}-a", "split": split,
             "semantic_logit": 4.0, "task_logit": 4.0,
             "synthetic_proxy_y_sem": 1, "synthetic_proxy_y_task": 1,
             "calibration_eligible": False},
            {"case_id": f"{split}-two", "family_id": f"{split}-b", "split": split,
             "semantic_logit": -4.0, "task_logit": -4.0,
             "synthetic_proxy_y_sem": 0, "synthetic_proxy_y_task": 0,
             "calibration_eligible": False},
            {"case_id": f"{split}-three", "family_id": f"{split}-c", "split": split,
             "semantic_logit": 2.0, "task_logit": 1.0,
             "synthetic_proxy_y_sem": 1, "synthetic_proxy_y_task": None,
             "calibration_eligible": False},
        ]
        path = root / f"{split}_raw_logits.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        files[split] = {"raw_logits_file": path.name,
                        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                        "metrics": {"sem": {"count": 3}}}
    report = {"experiment_complete": True,
              "schema_version": "v3-synthetic-dualhead-training-1",
              "task_head_scope": "synthetic_virtual_inventory_only",
              "deployment_calibration_allowed": False, "human_reviewed_y_task": 0,
              "trained_model_sha256": sha,
              "training_data_manifest_sha256": "training-digest-fixture",
              "holdout_and_auxiliary": files}
    (root / "FINAL_REPORT.json").write_text(json.dumps(report), encoding="utf-8")
    return root


def test_full_held_out_synthetic_calibration_does_not_create_deployment_profile(tmp_path, monkeypatch):
    train = _fake_completed_release(tmp_path / "training")
    monkeypatch.setattr(cal, "_private_target", lambda path: Path(path))
    output = tmp_path / "calibrated"
    report = cal.calibrate(train, output)
    assert report["deployment_validated"] is False
    assert report["production_calibration_file"] is None
    assert report["real_task_confidence_supported"] is False
    assert report["held_out_final_test"]["task"]["count"] == 2
    assert report["held_out_final_test"]["sem"]["count"] == 3
    assert (output / "SYNTHETIC_RESEARCH_REPORT.json").is_file()
    assert not (output / "calibration.json").exists()
    with pytest.raises(FileExistsError):
        cal.calibrate(train, output)


def test_tampered_logits_and_duplicate_family_fail_closed(tmp_path):
    trained = _fake_completed_release(tmp_path / "train")
    file = trained / "policy_tuning_raw_logits.jsonl"
    file.write_text(file.read_text(encoding="utf-8") + "{}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="changed frozen raw logits"):
        cal.load_completed(trained)


def test_calibration_rejects_missing_binary_class_and_invalid_temps():
    with pytest.raises(ValueError):
        cal.fit_temperature([1., 2.], [1, 1]) if len({1, 1}) < 2 else None
    with pytest.raises(ValueError):
        cal.nll_at_temperature([1.], [1], 0.)
    with pytest.raises(ValueError):
        cal.nll_at_temperature([float("nan")], [1], 1.0)
