"""R3 FIND_FILE semantic-only opt-in: no R2 regression or fabricated Q_task."""
import contextlib
import hashlib
import json
import sys
import types

import pytest

from src.verifier.full_research_runtime import FullDualHeadResearchScorer, inspect_full_release
from v33_integration.dual_head import registry_id


def _release(tmp_path, *, r3):
    root = tmp_path / "release"
    (root / "tokenizer").mkdir(parents=True)
    (root / "encoder_config").mkdir()
    (root / "tokenizer/tokenizer_config.json").write_text("{}", encoding="utf8")
    (root / "encoder_config/config.json").write_text("{}", encoding="utf8")
    (root / "model.safetensors").write_bytes(b"R3-test-only-not-neural-weights")
    digest = hashlib.sha256((root / "model.safetensors").read_bytes()).hexdigest()
    feature_order = [
        "asr_avg_logprob", "asr_no_speech_prob", "asr_min_predicted_critical_word_prob",
        "nlu_intent_prob", "nlu_intent_margin", "nlu_min_slot_confidence",
        "entity_top_score", "entity_margin", "entity_candidate_count",
        "source_exists", "destination_exists", "is_mutation",
    ]
    final = {
        "schema": "v3-full-trained-synthetic-two-head-1",
        "full_model_sha256": digest, "base_weight_sha256": "a"*64,
        "selected_best_epoch": 1, "training_epochs_completed": 4,
        "both_heads_retrained": True, "trainable_encoder": True,
        "feature_order": feature_order, "numeric_feature_count": 24,
        "actual_qwen_proposals_in_training": 0,
        "deployment_task_head_validated": False, "execution_authorized": False,
        "head_results": {"sem": {"temperature": 1.1}, "task": {"temperature": 1.2}},
    }
    complete = {"model_sha256": digest, "best_epoch": 1, "epochs_completed": 4,
                "trained_semantic_head": True, "trained_task_head": True,
                "trained_encoder": True}
    verified = {"best_model_sha256": digest, "both_heads_weight_changed": True,
                "encoder_weight_changed": True, "reload_logits_identical": True}
    calibration = {"temperatures": {"sem": 1.1, "task": 1.2},
        "calibration_eligible_for_real_windows": False,
        "production_deployment_authorized": False,
        "risk_domain": "programmatic_synthetic_virtual_workspace_only"}
    if r3:
        final.update({"find_file_semantic_trained": True,
            "find_file_task_head_trained": False,
            "r3_data_manifest_sha256": "c"*64,
            "r3_evaluation_gate": "RESEARCH_CANDIDATE_REVIEW"})
        calibration["find_file_task_head_eligible"] = False
        scope = {"schema": "v3-find-file-r3-semantics-1",
            "semantic_eligible": True, "task_eligible": False,
            "training_data_manifest_sha256": "c"*64,
            "production_deployment_authorized": False}
        (root / "FIND_FILE_SCOPE.json").write_text(json.dumps(scope))
    for filename, payload in (
        ("FINAL_REPORT.json", final),
        ("TRAINING_COMPLETE.json", complete),
        ("TWO_HEAD_RELOAD_VERIFIED.json", verified),
        ("SYNTHETIC_CALIBRATION_ONLY.json", calibration),
    ):
        (root / filename).write_text(json.dumps(payload), encoding="utf8")
    return root


def test_r2_remains_five_intents(tmp_path):
    details = inspect_full_release(_release(tmp_path, r3=False))
    assert details["find_file_semantic_trained"] is False


def test_r3_semantic_scope_is_validated(tmp_path):
    release = _release(tmp_path, r3=True)
    assert inspect_full_release(release)["find_file_semantic_trained"] is True
    (release / "FIND_FILE_SCOPE.json").unlink()
    with pytest.raises(ValueError, match="Missing R3"):
        inspect_full_release(release)


def test_r3_rejects_find_task_claim_without_evidence(tmp_path):
    root = _release(tmp_path, r3=True)
    scope_path = root / "FIND_FILE_SCOPE.json"
    scope = json.loads(scope_path.read_text())
    scope["task_eligible"] = True
    scope_path.write_text(json.dumps(scope))
    with pytest.raises(ValueError, match="Invalid R3"):
        inspect_full_release(root)


def test_r3_only_find_file_qsem_and_no_qtask(monkeypatch):
    from src.resolver.er_runtime import Registry, Resolver
    from src.shared.contracts import ASRResult, ParseResult, SlotSpan
    from src.integration.dry_run import _adapt_proposal

    text = "Find budget_report.txt"
    query = "budget_report.txt"
    registry = Registry([{"entity_id": "app", "entity_type": "app",
                          "name": "Notepad"}], "r3-find-test")
    prop, evidence = Resolver(registry).resolve_action(
        {"intent": "FIND_FILE", "slots": [{"role": "QUERY", "value": query}]},
        request_id="req-find")
    assert prop["resolution_status"] == "complete"
    asr = ASRResult("0.1", "req-find", text, "ok", "manual", 0.)
    parse = ParseResult("0.1", "req-find", text, "FIND_FILE", {},
                        [SlotSpan("QUERY", text.index(query),
                                  text.index(query)+len(query), query)],
                        parser_producer="qwen")
    class Tensor:
        shape = (1, 12)
        def to(self, *args, **kwargs):
            return self
    class Logit:
        def __init__(self, value):
            self.value = value
        def item(self):
            return self.value
    class Tokenizer:
        def __call__(self, *args, **kwargs):
            return {"input_ids": Tensor(), "attention_mask": Tensor()}
    class Network:
        def __call__(self, *args):
            return Logit(3.0), Logit(8.0)
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(
        inference_mode=contextlib.nullcontext,
        float32="float32", tensor=lambda *a, **k: Tensor()))
    details = {"checkpoint_sha256": "b"*64, "base_sha256": "a"*64,
        "calibration_sha256": "c"*64, "temperatures": {"sem": 1.1, "task": 1.2},
        "find_file_semantic_trained": True}
    scorer = FullDualHeadResearchScorer(registry=registry, model=Network(),
                                        tokenizer=Tokenizer(), details=details)
    scored = scorer.score(asr, parse, _adapt_proposal(prop), evidence,
                          resolver_config_id=registry_id(registry))
    assert scored.status == "research_semantic_only_find_file"
    assert scored.q_sem is not None
    assert scored.q_task is None and scored.task_logit is None
    assert scored.task_head_enabled is False
    assert scored.task_head_validated is False

    # Same structurally valid FIND_FILE request must remain unscored under R2.
    r2 = FullDualHeadResearchScorer(registry=registry, model=Network(),
        tokenizer=Tokenizer(), details={**details, "find_file_semantic_trained": False})
    legacy = r2.score(asr, parse, _adapt_proposal(prop), evidence,
                      resolver_config_id=registry_id(registry))
    assert legacy.q_sem is None and legacy.q_task is None
    assert legacy.status == "invalid_identity_or_non_scoring_intent"
