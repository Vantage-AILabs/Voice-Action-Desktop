"""V3 Colab full two-head release: hash-lock and local read-only research scoring.

Model/weight loading is tested separately by the user's actual Colab fresh reload.
No Windows action, no artificial claim of deployment-valid task probability.
"""
import contextlib
import hashlib
import json
import sys
import types

import pytest

from src.verifier.full_research_runtime import (
    FullDualHeadResearchScorer, inspect_full_release,
)
from src.integration.v33.dual_head import registry_id


def make_release(tmp_path):
    root = tmp_path / "full-model"
    (root / "tokenizer").mkdir(parents=True)
    (root / "encoder_config").mkdir()
    (root / "tokenizer/tokenizer_config.json").write_text("{}", encoding="utf8")
    (root / "encoder_config/config.json").write_text("{}", encoding="utf8")
    (root / "model.safetensors").write_bytes(b"test-fixture-not-model")
    digest = hashlib.sha256((root / "model.safetensors").read_bytes()).hexdigest()
    feature_order = (
        "asr_avg_logprob", "asr_no_speech_prob", "asr_min_predicted_critical_word_prob",
        "nlu_intent_prob", "nlu_intent_margin", "nlu_min_slot_confidence",
        "entity_top_score", "entity_margin", "entity_candidate_count",
        "source_exists", "destination_exists", "is_mutation",
    )
    final = {
        "schema": "v3-full-trained-synthetic-two-head-1",
        "full_model_sha256": digest, "base_weight_sha256": "a" * 64,
        "selected_best_epoch": 2, "training_epochs_completed": 5,
        "both_heads_retrained": True, "trainable_encoder": True,
        "feature_order": list(feature_order), "numeric_feature_count": 24,
        "actual_qwen_proposals_in_training": 0,
        "deployment_task_head_validated": False, "execution_authorized": False,
        "head_results": {"sem": {"temperature": 6.0}, "task": {"temperature": 1.5}},
    }
    complete = {"model_sha256": digest, "best_epoch": 2, "epochs_completed": 5,
                "trained_semantic_head": True, "trained_task_head": True,
                "trained_encoder": True}
    verified = {"best_model_sha256": digest, "both_heads_weight_changed": True,
                "encoder_weight_changed": True, "reload_logits_identical": True}
    cal = {"temperatures": {"sem": 6.0, "task": 1.5},
           "calibration_eligible_for_real_windows": False,
           "production_deployment_authorized": False,
           "risk_domain": "programmatic_synthetic_virtual_workspace_only"}
    for name, body in (("FINAL_REPORT.json", final), ("TRAINING_COMPLETE.json", complete),
                       ("TWO_HEAD_RELOAD_VERIFIED.json", verified),
                       ("SYNTHETIC_CALIBRATION_ONLY.json", cal)):
        (root / name).write_text(json.dumps(body), encoding="utf8")
    return root


def test_accept_complete_full_checkpoint_without_old_task_overlay(tmp_path):
    root = make_release(tmp_path)
    report = inspect_full_release(root)
    assert report["selected_best_epoch"] == 2
    assert report["deployable"] is False
    from src.desktop_app.models import inspect_release
    readiness = inspect_release("verifier", {"path": str(root), "device": "cpu"})
    assert readiness["ready_to_load"] is True
    assert readiness["research_dual_head"] is True
    assert "overlay" not in readiness["files"]
    assert "calibration" not in readiness["files"]


def test_reject_unexpected_or_tampered_weights_and_fake_deployment(tmp_path):
    root = make_release(tmp_path)
    (root / "model.safetensors").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="incompatible"):
        inspect_full_release(root)
    root = make_release(tmp_path / "fresh")
    cal_path = root / "SYNTHETIC_CALIBRATION_ONLY.json"
    cal = json.loads(cal_path.read_text())
    cal["production_deployment_authorized"] = True
    cal_path.write_text(json.dumps(cal))
    with pytest.raises(ValueError, match="incompatible"):
        inspect_full_release(root)


def test_models_scorer_reuses_new_full_release_without_overlay(tmp_path, monkeypatch):
    from src.desktop_app.models import Models
    root = make_release(tmp_path)
    calls = []
    class Fake:
        def __init__(self, registry):
            self.registry = registry
        def with_registry(self, registry):
            calls.append(registry)
            return Fake(registry)
    m = Models()
    m.loaded["verifier"] = Fake("first")
    m.specs["verifier"] = {"path": str(root), "device": "cpu"}
    rebound = m.scorer("new")
    assert rebound.registry == "new" and calls == ["new"]


def test_two_heads_score_current_bound_proposal_without_os_authority(monkeypatch):
    from src.resolver.er_runtime import Registry, Resolver
    from src.shared.contracts import (
        ASRResult, ParseResult, SlotSpan,
    )
    from src.integration.dry_run import _adapt_proposal
    registry = Registry([{"entity_id": "app1", "entity_type": "app",
                          "name": "Notepad"}], "v1")
    prop, evidence = Resolver(registry).resolve_action(
        {"intent": "OPEN_APP", "slots": [{"role": "APP", "value": "Notepad"}]},
        request_id="req-1")
    assert prop["resolution_status"] == "complete"
    asr = ASRResult("0.1", "req-1", "Open Notepad", "ok", "manual", 0.0)
    parse = ParseResult("0.1", "req-1", "Open Notepad", "OPEN_APP", {},
                        [SlotSpan("APP", 5, 12, "Notepad")], parser_producer="qwen")
    class Tensor:
        shape = (1, 8)
        def to(self, device):return self
    class Logit:
        def __init__(self, value):self.value = value
        def item(self):return self.value
    class Tokenizer:
        def __call__(self, *args, **kw):
            return {"input_ids": Tensor(), "attention_mask": Tensor()}
    class Network:
        def eval(self):return self
        def __call__(self, *args):return Logit(3.0), Logit(-2.0)
    fake_torch = types.SimpleNamespace(
        inference_mode=contextlib.nullcontext,
        float32="float32", tensor=lambda *args, **kwargs: Tensor())
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    scorer = FullDualHeadResearchScorer(
        registry=registry, model=Network(), tokenizer=Tokenizer(),
        details={"checkpoint_sha256": "b" * 64, "base_sha256": "a" * 64,
                 "calibration_sha256": "c" * 64, "temperatures": {"sem": 6, "task": 1.5}},
        device="cpu")
    result = scorer.score(asr, parse, _adapt_proposal(prop), evidence,
                          resolver_config_id=registry_id(registry))
    assert result.status == "research_dual_calibrated"
    assert result.q_sem is not None and result.q_task is not None
    assert result.task_head_validated is False
    assert result.task_logit == -2.0 and result.semantic_logit == 3.0
    assert result.missing_mask[9] is True and result.missing_mask[10] is True
    wrong_asr = ASRResult("0.1", "different", "Open Notepad", "ok", "manual", 0.0)
    blocked = scorer.score(wrong_asr, parse, _adapt_proposal(prop), evidence,
                           resolver_config_id=registry_id(registry))
    assert blocked.q_sem is None and blocked.q_task is None
