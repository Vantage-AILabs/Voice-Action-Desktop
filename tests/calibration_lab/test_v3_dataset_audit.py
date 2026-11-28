"""V3 Stage-2 dataset provenance/leakage regression, all synthetic/no OS."""
import json

import pytest

from scripts.calibration_lab_suites import write_suite
from scripts.v3_dataset_audit import audit, inspect_suite, main


@pytest.fixture
def original_suites(tmp_path):
    balanced = tmp_path / "balanced"
    stress = tmp_path / "stress"
    write_suite(balanced, "balanced", seed=17)
    write_suite(stress, "stress", seed=17)
    return balanced, stress


def test_stage2_detects_frozen_cross_suite_reuse_and_split_disagreement(original_suites):
    balanced, stress = original_suites
    r = audit(balanced, stress)
    assert r["status"] == "INTEGRITY_VERIFIED_WITH_LEAKAGE_WARNINGS"
    assert r["balanced"]["cases"] == 256
    assert r["stress"]["cases"] == 800
    assert r["balanced"]["family_cross_split_count"] == 0
    assert r["stress"]["family_cross_split_count"] == 0
    assert r["balanced"]["normalized_text_unique"] == 206
    assert r["stress"]["normalized_text_unique"] == 620
    assert r["balanced"]["normalized_text_cross_split_count"] == 10
    assert r["stress"]["normalized_text_cross_split_count"] == 12
    assert r["cross_suite"]["shared_case_ids"] == 256
    assert r["cross_suite"]["shared_identical_text_and_slots"] == 256
    assert r["cross_suite"]["shared_case_ids_with_different_splits"] == 112
    assert r["cross_suite"]["cross_suite_independent"] is False
    assert r["balanced"]["deployment_calibration_allowed"] is False
    assert r["stress"]["human_label_count"] == 0


def test_stage2_rejects_hash_mismatch_without_changing_source(original_suites):
    balanced, _ = original_suites
    cases = balanced / "cases.jsonl"
    cases.write_text(cases.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    # Source layout requires /dataset; create manifest-backed test directory.
    import shutil
    folder = balanced.parent / "edited_run"
    shutil.copytree(balanced, folder / "dataset")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        inspect_suite(folder)


def test_stage2_rejects_false_real_world_calibration_claim(original_suites):
    balanced, _ = original_suites
    import shutil
    folder = balanced.parent / "false_real"
    shutil.copytree(balanced, folder / "dataset")
    manifest_file = folder / "dataset" / "manifest.json"
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    manifest["deployment_calibration_allowed"] = True
    manifest_file.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="deployment-calibration"):
        inspect_suite(folder)


def test_stage2_cli_writes_once_and_redacts_utterance_text(original_suites, tmp_path):
    b, s = original_suites
    import shutil
    a = tmp_path / "balanced_run"
    z = tmp_path / "stress_run"
    shutil.copytree(b, a / "dataset")
    shutil.copytree(s, z / "dataset")
    out = tmp_path / "audits" / "stage2.json"
    assert main(["--balanced", str(a), "--stress", str(z), "--out", str(out)]) == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["cross_suite"]["shared_case_ids"] == 256
    assert "Open Editor_000" not in out.read_text(encoding="utf-8")
    assert str(tmp_path) not in out.read_text(encoding="utf-8")
    with pytest.raises(FileExistsError):
        main(["--balanced", str(a), "--stress", str(z), "--out", str(out)])


def test_stage2_proxy_queue_cannot_be_labeled_deployment_eligible(original_suites, tmp_path):
    import shutil, hashlib
    b, _ = original_suites
    run = tmp_path / "proxy_run"
    shutil.copytree(b, run / "dataset")
    (run / "qwen").mkdir()
    data = b"{}\n"
    (run / "qwen" / "local_nlu_predictions.jsonl").write_bytes(data)
    manifest = json.loads((b / "manifest.json").read_text(encoding="utf-8"))
    (run / "qwen" / "manifest.json").write_text(json.dumps({
        "predictions_sha256": hashlib.sha256(data).hexdigest(),
        "cases_sha256": manifest["sha256"]["cases.jsonl"],
        "registry_sha256": manifest["sha256"]["registry.json"],
        "real_asr_evaluation": False,
        "nlu_inference_executed": True,
    }), encoding="utf-8")
    (run / "qwen" / "verifier_proxy_queue.jsonl").write_text(
        json.dumps({"calibration_eligible": True, "human_reviewed": False,
                    "real_asr": False}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="incorrectly promoted"):
        inspect_suite(run)
