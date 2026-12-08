"""Stage 04: best-effort, *new* research-only score for a clarified proposal.

The original verifier result is never portable to a changed proposal. Re-run
the actual NLU -> resolver -> verifier on a clearly labeled composite of the
original command and explicit user clarification. Only display the resulting
score if the fresh, registry-bound proposal is *exactly* the manually clarified
action. No score from this module is a safety clearance or execution token.

A short option number can refer to a live, previously approved registry record.
We resolve that option to its verified name for the diagnostic transcript, and
disclose the resulting mixed user/system provenance. This is NOT voice gold.
"""
from __future__ import annotations

import math
import uuid
from collections.abc import Callable

from src.shared.contracts import ASRResult
from src.integration.v33.v32_guard import fingerprint

_SUPPORTED = frozenset(
    {"OPEN_APP", "COPY_FILE", "MOVE_FILE", "RENAME_FILE", "CREATE_FOLDER"}
)
_PRODUCER = "desktop-clarification-composite-research-only"


def _unavailable(reason: str) -> dict:
    return {
        "state": "not_scored_after_clarification",
        "reason_code": reason,
        "verifier_result": None,
        "observation": None,
        "input_provenance": "original_user_text_plus_explicit_clarification",
        "execution_authorized": False,
    }


def _answer_phrase(answer: dict, workspace) -> str | None:
    """Convert *confirmed* option ID to a name, never fuzzy-guess a candidate."""
    selected = answer.get("selected_entity_id")
    if selected is not None:
        entry = workspace.registry.by_id.get(selected)
        if not isinstance(entry, dict) or entry.get("active", True) is False:
            return None
        label = entry.get("name")
    else:
        label = answer.get("answer_text")
    if not isinstance(label, str) or not label.strip():
        return None
    return label.strip()


def _valid_probability(number) -> bool:
    return type(number) in (float, int) and math.isfinite(number) and 0 <= number <= 1


def research_rescore_clarification(
    *,
    observe_fn: Callable,
    models,
    workspace,
    original_asr: ASRResult,
    answers: list[dict],
    revised: dict,
    mode: str,
) -> dict:
    """Return a new bound diagnostic, or explicit UNKNOWN; never call execute().

    Crucially, this does not feed the *manually edited* proposal directly to a
    neural scorer with the *old* ParseResult. That would violate evidence
    binding and invent aligned spans. Instead the real NLU must reproduce
    EXACTLY the revised intent and arguments from new, disclosed text.
    """
    if revised.get("intent") not in _SUPPORTED or revised.get("resolution_status") != "complete":
        return _unavailable("unsupported_or_unresolved_intent")
    original_text = getattr(original_asr, "recognized_text", None)
    if not isinstance(original_text, str) or not original_text.strip():
        return _unavailable("original_text_unavailable")
    phrases = []
    for answer in answers:
        phrase = _answer_phrase(answer, workspace)
        if phrase is None:
            return _unavailable("clarification_text_unavailable")
        phrases.append(phrase)
    if not phrases:
        return _unavailable("no_explicit_clarification")
    transcript = " ".join([original_text.strip(), *phrases])
    if len(transcript) > 4096:
        return _unavailable("clarified_text_too_long")

    # A brand-new request with honest synthetic/composite provenance.
    refreshed_asr = ASRResult(
        "0.1", uuid.uuid4().hex, transcript, "ok", _PRODUCER, 0.0
    )
    try:
        observed = observe_fn(models, workspace, refreshed_asr, nlu_mode=mode)
    except Exception as exc:
        # Diagnostic failures must not activate or bypass any executor gate.
        return _unavailable("fresh_observation_" + type(exc).__name__)

    if not isinstance(observed, dict):
        return _unavailable("fresh_observation_invalid")
    proposal = observed.get("action_proposal")
    if not isinstance(proposal, dict):
        return _unavailable("fresh_proposal_missing")
    if (
        proposal.get("schema_version") != "0.1"
        or proposal.get("intent") != revised.get("intent")
        or proposal.get("arguments") != revised.get("arguments")
        or proposal.get("resolution_status") != "complete"
        or proposal.get("workspace_version") != workspace.registry.workspace_version
        or proposal.get("request_id") != refreshed_asr.request_id
        or observed.get("request_id") != refreshed_asr.request_id
        or observed.get("execution_authorized") is not False
    ):
        return _unavailable("fresh_proposal_not_identical_to_clarified_choice")

    score = observed.get("verifier_result")
    if not isinstance(score, dict):
        return _unavailable("fresh_verifier_unavailable")
    if (
        score.get("request_id") != refreshed_asr.request_id
        or score.get("proposal_fingerprint") != fingerprint(proposal)
        or score.get("task_head_validated") is not False
        or score.get("status") != "research_dual_calibrated"
        or not _valid_probability(score.get("q_sem"))
        or (score.get("q_task") is not None and not _valid_probability(score.get("q_task")))
    ):
        return _unavailable("fresh_verifier_identity_or_score_unusable")

    return {
        "state": "research_rescored_after_clarification",
        "reason_code": "exact_fresh_proposal_bound_research_score_only",
        "verifier_result": score,
        "observation": observed,
        "input_provenance": (
            "original_user_text_plus_selected_registry_names"
            if any(x.get("selected_entity_id") is not None for x in answers)
            else "original_user_text_plus_explicit_user_answers"
        ),
        "execution_authorized": False,
    }
