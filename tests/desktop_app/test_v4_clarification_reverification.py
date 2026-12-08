"""Stage04 regression: scores after clarification must be newly inferred and bound.

These tests use fake NLU/Verifier fixtures, not production weights. No file
operation is executed; Windows still requires a separate exact confirmation.
"""
from __future__ import annotations

from dataclasses import asdict
from types import SimpleNamespace

from src.desktop_app.clarification_reverification import research_rescore_clarification
from src.desktop_app.service import DesktopService
from src.integration.windows_apps import build_registry
from src.shared.contracts import ASRResult, VerifierResult
from src.integration.v33.v32_guard import fingerprint


def _proposal(request_id, workspace_version):
    return {
        "schema_version": "0.1",
        "request_id": request_id,
        "workspace_version": workspace_version,
        "intent": "COPY_FILE",
        "arguments": {
            "app_id": None, "source_id": "fs-a",
            "destination_id": "fs-dest", "new_name": None, "query": None,
        },
        "resolution_status": "complete",
        "missing_fields": [],
        "ambiguities": [],
    }


def _unit_fixture():
    registry = SimpleNamespace(
        workspace_version="workspace-1",
        by_id={"fs-dest": {"name": "dest", "active": True}},
    )
    workspace = SimpleNamespace(registry=registry)
    original = ASRResult("0.1", "original-request", "copy a.txt",
                         "ok", "desktop-manual-text", 0.0)
    revised = _proposal("original-request", registry.workspace_version)
    return workspace, original, revised


def test_reverification_has_fresh_request_binding_not_original():
    workspace, original, revised = _unit_fixture()
    seen = []

    def observe(models, ws, asr, *, nlu_mode):
        seen.append((asr, nlu_mode))
        proposal = _proposal(asr.request_id, ws.registry.workspace_version)
        score = {
            "request_id": asr.request_id,
            "proposal_fingerprint": fingerprint(proposal),
            "status": "research_dual_calibrated",
            "task_head_validated": False,
            "q_sem": 0.84,
            "q_task": 0.63,
        }
        return {
            "request_id": asr.request_id,
            "action_proposal": proposal,
            "verifier_result": score,
            "execution_authorized": False,
        }

    result = research_rescore_clarification(
        observe_fn=observe, models=object(), workspace=workspace,
        original_asr=original,
        answers=[{"field": "destination_id", "answer_text": "dest"}],
        revised=revised, mode="qwen_only")
    assert result["state"] == "research_rescored_after_clarification"
    assert result["verifier_result"]["q_sem"] == 0.84
    assert result["verifier_result"]["q_task"] == 0.63
    assert result["execution_authorized"] is False
    assert seen[0][0].request_id != original.request_id
    assert seen[0][0].recognized_text == "copy a.txt dest"
    assert "research-only" in seen[0][0].asr_producer
    assert seen[0][1] == "qwen_only"


def test_reverification_refuses_new_model_proposal_that_disagrees():
    workspace, original, revised = _unit_fixture()

    def observe(models, ws, asr, *, nlu_mode):
        proposal = _proposal(asr.request_id, ws.registry.workspace_version)
        proposal["arguments"]["destination_id"] = "fs-attacker"
        return {
            "request_id": asr.request_id,
            "action_proposal": proposal,
            "verifier_result": {
                "request_id": asr.request_id,
                "proposal_fingerprint": fingerprint(proposal),
                "q_sem": 0.999,
                "q_task": 0.999,
                "task_head_validated": False,
                "status": "research_dual_calibrated",
            },
            "execution_authorized": False,
        }

    result = research_rescore_clarification(
        observe_fn=observe, models=object(), workspace=workspace,
        original_asr=original,
        answers=[{"field": "destination_id", "answer_text": "dest"}],
        revised=revised, mode="qwen_only")
    assert result["state"] == "not_scored_after_clarification"
    assert result["reason_code"] == "fresh_proposal_not_identical_to_clarified_choice"
    assert result["verifier_result"] is None


def test_reverification_refuses_old_or_forged_score_identity():
    workspace, original, revised = _unit_fixture()

    def observe(models, ws, asr, *, nlu_mode):
        proposal = _proposal(asr.request_id, ws.registry.workspace_version)
        return {
            "request_id": asr.request_id,
            "action_proposal": proposal,
            "verifier_result": {
                "request_id": original.request_id,  # attack: OLD binding
                "proposal_fingerprint": fingerprint(proposal),
                "status": "research_dual_calibrated",
                "task_head_validated": False,
                "q_sem": 0.99,
                "q_task": 0.99,
            },
            "execution_authorized": False,
        }

    result = research_rescore_clarification(
        observe_fn=observe, models=object(), workspace=workspace,
        original_asr=original,
        answers=[{"field": "destination_id", "answer_text": "dest"}],
        revised=revised, mode="qwen_only")
    assert result["verifier_result"] is None
    assert result["reason_code"] == "fresh_verifier_identity_or_score_unusable"


def test_explicit_option_uses_only_live_selected_registry_name():
    workspace, original, revised = _unit_fixture()
    seen = []

    def observe(models, ws, asr, *, nlu_mode):
        seen.append(asr.recognized_text)
        return {"request_id": asr.request_id, "action_proposal": None,
                "execution_authorized": False}

    result = research_rescore_clarification(
        observe_fn=observe, models=object(), workspace=workspace,
        original_asr=original,
        answers=[{"field": "destination_id", "selected_entity_id": "fs-dest"}],
        revised=revised, mode="distilbert_only")
    assert seen == ["copy a.txt dest"]
    assert result["state"] == "not_scored_after_clarification"
    assert result["execution_authorized"] is False

    seen.clear()
    result = research_rescore_clarification(
        observe_fn=observe, models=object(), workspace=workspace,
        original_asr=original,
        answers=[{"field": "destination_id", "selected_entity_id": "forged-id"}],
        revised=revised, mode="distilbert_only")
    assert seen == []
    assert result["verifier_result"] is None


class ConditionalParser:
    def __init__(self, *, complete_on_reply=True):
        self.complete_on_reply = complete_on_reply

    def predict(self, text):
        slots = [{"role": "SOURCE", "value": "a.txt"}]
        if self.complete_on_reply and "dest" in text:
            slots.append({"role": "DESTINATION", "value": "dest"})
        return {"intent": "COPY_FILE", "slots": slots}


class ResearchOnlyScorer:
    def __init__(self, registry):
        self.registry = registry

    def score(self, asr, parse, proposal, evidence, *, resolver_config_id):
        return VerifierResult(
            proposal.request_id, fingerprint(asdict(proposal)),
            "0.1", {}, q_sem=0.82, q_task=0.71,
            task_head_validated=False,
            status="research_dual_calibrated",
        )


class FakeModels:
    def __init__(self, parser):
        self.loaded = {"qwen": parser, "verifier": object()}

    def scorer(self, registry):
        return ResearchOnlyScorer(registry)


def _app(tmp_path, parser):
    root = tmp_path / "approved"
    root.mkdir()
    (root / "a.txt").write_text("preserve this", encoding="utf-8")
    (root / "dest").mkdir()
    return root, DesktopService(
        FakeModels(parser), {"roots": [str(root)], "apps": build_registry([])})


def test_desktop_two_turn_computes_new_score_but_never_executes(tmp_path):
    root, service = _app(tmp_path, ConditionalParser())
    first = service.prepare(text="copy a.txt")
    assert first["review"] is None
    assert first["dialogue"]["field"] == "destination_id"
    answer = service.answer_clarification("dest")
    assert answer["status"] == "review_ready"
    assert answer["clarification_reverification"]["state"] == "research_rescored_after_clarification"
    assert answer["trace"]["verifier"]["q_sem"] == 0.82
    assert answer["trace"]["verifier"]["q_task"] == 0.71
    assert answer["trace"]["verifier"]["task_head_validated"] is False
    assert answer["trace"]["policy"]["execution_authorized"] is False
    assert answer["review"]["phrase"].startswith("CONFIRM ")
    assert not (root / "dest" / "a.txt").exists()
    assert service.execute(answer["review"]["token"], "yes")["status"] == "blocked"
    assert not (root / "dest" / "a.txt").exists()


def test_desktop_fallback_is_unknown_when_fresh_nlu_cannot_complete(tmp_path):
    root, service = _app(tmp_path, ConditionalParser(complete_on_reply=False))
    first = service.prepare(text="copy a.txt")
    assert first["dialogue"]["field"] == "destination_id"
    answer = service.answer_clarification("dest")
    assert answer["status"] == "review_ready"
    assert answer["clarification_reverification"]["state"] == "not_scored_after_clarification"
    assert answer["trace"]["verifier"]["q_sem"] is None
    assert answer["trace"]["verifier"]["q_task"] is None
    assert answer["trace"]["verifier"]["task_head_validated"] is False
    assert answer["review"]["phrase"].startswith("CONFIRM ")
    assert not (root / "dest" / "a.txt").exists()


def test_changed_workspace_still_blocks_clarification_before_new_scoring(tmp_path):
    root, service = _app(tmp_path, ConditionalParser())
    first = service.prepare(text="copy a.txt")
    assert first["dialogue"]["status"] == "awaiting_reply"
    (root / "new_unapproved_file.txt").write_text("changed", encoding="utf-8")
    answer = service.answer_clarification("dest")
    assert answer["status"] == "blocked"
    assert answer["review"] is None
    assert service.executor is None
