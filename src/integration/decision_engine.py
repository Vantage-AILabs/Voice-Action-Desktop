"""Pure, fail-closed dialogue routing for observational desktop proposals.

Confidence *bands* are accepted only from an explicitly validated, bound,
calibrated provider. Numeric lexical similarity and uncalibrated verifier logits
are never treated as calibrated probabilities. No function authorizes execution.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from typing import Literal


@dataclass(frozen=True)
class Candidate:
    entity_id: str
    name: str
    detail: str = ""


@dataclass(frozen=True)
class CalibratedBand:
    """An external *trusted provider* must attest this input; tests use fixtures.

    This type is not an authorization token and cannot activate the executor.
    """
    request_id: str
    proposal_fingerprint: str
    calibration_id: str
    band: Literal["high", "uncertain", "low"]
    validated: bool = False


@dataclass(frozen=True)
class DialogueDecision:
    request_id: str
    proposal_fingerprint: str
    workspace_version: str
    route: str
    reason_code: str
    question: str | None = None
    clarification_field: str | None = None
    candidates: tuple[Candidate, ...] = ()
    execution_authorized: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


_FIELD_QUESTIONS = {
    "app_id": "Which application did you mean?",
    "source_id": "Which file did you mean?",
    "destination_id": "Which destination folder did you mean?",
    "new_name": "What new name should I use?",
    "query": "What file should I search for?",
}
_MUTATIONS = {"CREATE_FOLDER", "COPY_FILE", "MOVE_FILE", "RENAME_FILE"}
_SUPPORTED = {"OPEN_APP", "FIND_FILE", *_MUTATIONS, "NO_ACTION", "OOS"}


def _fingerprint(proposal: dict) -> str:
    value = json.dumps(proposal, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return sha256(value.encode("utf-8")).hexdigest()


def _candidates(registry: dict | None, ids: list[str]) -> tuple[Candidate, ...]:
    if not isinstance(registry, dict) or not isinstance(registry.get("entities"), list):
        return ()
    if not ids or len(ids) > 5 or len(set(ids)) != len(ids):
        return ()
    records = registry["entities"]
    chosen = []
    for entity_id in ids:
        matches = [entry for entry in records if isinstance(entry, dict)
                   and entry.get("entity_id") == entity_id and entry.get("active", True)]
        if len(matches) != 1 or not isinstance(matches[0].get("name"), str):
            return ()
        item = matches[0]
        location = item.get("canonical_location")
        chosen.append(Candidate(entity_id, item["name"],
                                location if isinstance(location, str) else ""))
    return tuple(chosen)


def _calibration_usable(output: dict, signal: CalibratedBand | None,
                        request_id: str, fingerprint: str) -> bool:
    if not isinstance(signal, CalibratedBand) or not signal.validated:
        return False
    if not signal.calibration_id.strip() or signal.band not in {"high", "uncertain", "low"}:
        return False
    if signal.request_id != request_id or signal.proposal_fingerprint != fingerprint:
        return False
    verifier = output.get("verifier_result")
    if output.get("verifier_state") != "calibrated" or not isinstance(verifier, dict):
        return False
    return (verifier.get("request_id") == request_id
            and verifier.get("proposal_fingerprint") == fingerprint
            and verifier.get("calibration_id") == signal.calibration_id
            and verifier.get("status") == "calibrated")


def assess_dialogue(
    output: dict,
    *,
    registry: dict | None = None,
    calibrated_band: CalibratedBand | None = None,
) -> DialogueDecision:
    """Route an observed dry-run result to a non-executing next step.

    Ambiguity/required-slot questions come before confidence gates. A precise
    resolved OPEN_APP can be ready without confirmation *only* after a real,
    bound calibrated confidence band and successful read-only Windows preflight.
    """
    proposal = output.get("action_proposal") if isinstance(output, dict) else None
    if not isinstance(proposal, dict):
        return DialogueDecision("", "", "", "repeat", "no_usable_proposal",
                                "Could you repeat the command?")
    request_id = proposal.get("request_id", "")
    version = proposal.get("workspace_version", "")
    request_id = request_id if isinstance(request_id, str) else ""
    version = version if isinstance(version, str) else ""
    fingerprint = _fingerprint(proposal)

    def decision(route: str, reason: str, question: str | None = None,
                 field: str | None = None, choices: tuple[Candidate, ...] = ()):
        return DialogueDecision(request_id, fingerprint, version, route, reason,
                                question, field, choices)

    if not request_id or not version or proposal.get("schema_version") != "0.1":
        return decision("reject", "invalid_proposal_identity")
    if output.get("request_id") != request_id:
        return decision("reject", "request_identity_mismatch")
    prior = output.get("decision")
    if not isinstance(prior, dict) or prior.get("proposal_fingerprint") != fingerprint:
        return decision("reject", "unbound_policy_decision")
    if not isinstance(registry, dict) or registry.get("workspace_version") != version:
        return decision("reject", "stale_or_missing_registry")
    asr = output.get("asr_result")
    if not isinstance(asr, dict) or asr.get("status") != "ok" or not str(asr.get("recognized_text") or "").strip():
        return decision("repeat", "asr_unusable", "Could you repeat the command?")

    intent, status = proposal.get("intent"), proposal.get("resolution_status")
    if intent not in _SUPPORTED:
        return decision("reject", "unsupported_intent")
    if prior.get("route") == "reject" and prior.get("reason_code") not in {"hard_checks_required"}:
        return decision("reject", "upstream_policy_rejected")
    if intent == "NO_ACTION" or prior.get("route") == "no_action":
        return decision("no_action", "user_negated_or_cancelled")
    if intent == "OOS" or status in ("invalid", "out_of_scope"):
        return decision("reject", "invalid_or_out_of_scope")

    if status == "ambiguous":
        ambiguous = proposal.get("ambiguities", [])
        if not isinstance(ambiguous, list) or len(ambiguous) != 1:
            return decision("clarify", "ambiguous_multiple_fields",
                            "Please specify the file or folder.")
        item = ambiguous[0]
        if not isinstance(item, dict):
            return decision("reject", "invalid_ambiguity")
        field = item.get("field")
        ids = item.get("candidate_ids", [])
        if field not in {"app_id", "source_id", "destination_id"} or not isinstance(ids, list):
            return decision("reject", "invalid_ambiguity")
        choices = _candidates(registry, ids)
        if len(choices) < 2:
            return decision("clarify", "ambiguity_without_grounded_options",
                            _FIELD_QUESTIONS[field], field)
        question = _FIELD_QUESTIONS[field] + " Say the option number."
        return decision("choose", "multiple_valid_entities", question, field, choices)

    if status == "missing_fields":
        fields = proposal.get("missing_fields", [])
        if not isinstance(fields, list) or not fields or fields[0] not in _FIELD_QUESTIONS:
            return decision("reject", "invalid_missing_fields")
        field = fields[0]
        return decision("clarify", "required_field_unresolved", _FIELD_QUESTIONS[field], field)

    if status != "complete":
        return decision("reject", "invalid_resolution_status")
    if intent in _MUTATIONS:
        return decision("review_required", "filesystem_mutation_requires_separate_safety_review",
                        "Review the exact source and destination before proceeding.")
    if intent == "FIND_FILE":
        return decision("blocked", "filesystem_search_not_yet_integrated")

    # Only OPEN_APP is eligible for the confidence-based fast path in V1.
    if intent != "OPEN_APP":
        return decision("reject", "unsupported_intent")
    args = proposal.get("arguments", {})
    app_id = args.get("app_id") if isinstance(args, dict) else None
    if not isinstance(app_id, str) or not app_id.strip():
        return decision("reject", "missing_app_id")
    choices = _candidates(registry, [app_id])
    if len(choices) != 1:
        return decision("reject", "app_id_not_in_approved_registry")
    preflight = output.get("windows_app_preflight")
    if not isinstance(preflight, dict) or preflight.get("status") != "passed" \
            or preflight.get("execution_authorized") is not False:
        return decision("blocked", "windows_preflight_required")
    if not _calibration_usable(output, calibrated_band, request_id, fingerprint):
        return decision("blocked", "calibration_unavailable_not_blanket_confirmation")
    if calibrated_band.band == "low":
        return decision("repeat", "low_calibrated_confidence", "Could you repeat the command?")
    if calibrated_band.band == "uncertain":
        return decision("confirm", "uncertain_calibrated_confidence",
                        f"Did you mean {choices[0].name}? Please say Yes or No.",
                        "app_id", choices)
    # 'ready' is NOT permission to run the OS launcher; trusted executor checks,
    # identity rebinding, confirmation policy, and postconditions remain separate.
    return decision("ready", "high_calibrated_confidence_no_clarification")
