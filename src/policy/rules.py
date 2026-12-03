"""Non-writing policy baseline. Acceptance is a route, not execution authority."""
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path

from jsonschema import Draft202012Validator

from src.shared.contracts import ActionProposal, DecisionResult


_SCHEMA = Draft202012Validator(json.loads(
    (Path(__file__).resolve().parents[2] / "schemas" / "action_proposal.schema.json")
    .read_text(encoding="utf-8")
))
_MUTATIONS = {"CREATE_FOLDER", "COPY_FILE", "MOVE_FILE", "RENAME_FILE"}
_REQUIRED = {
    "OPEN_APP": {"app_id"},
    "FIND_FILE": {"query"},
    "CREATE_FOLDER": {"destination_id", "new_name"},
    "COPY_FILE": {"source_id", "destination_id"},
    "MOVE_FILE": {"source_id", "destination_id"},
    "RENAME_FILE": {"source_id", "new_name"},
}


def proposal_fingerprint(proposal: ActionProposal) -> str:
    canonical = json.dumps(asdict(proposal), sort_keys=True, separators=(",", ":"))
    return sha256(canonical.encode("utf-8")).hexdigest()


def decide(
    proposal: ActionProposal,
    *,
    current_workspace_version: str,
    checked_fingerprint: str | None = None,
    hard_check_failure: str | None = None,
    cancelled: bool = False,
    clarification_turns: int = 0,
    allow_copy_move_new_name: bool = False,
) -> DecisionResult:
    """Route a proposal. Pass checked_fingerprint only after trusted hard checks."""
    fingerprint = proposal_fingerprint(proposal)

    def result(route, reason, **fields):
        return DecisionResult(
            proposal.request_id, fingerprint, route, reason,
            policy_version="rules-pilot-0.1", **fields,
        )

    if cancelled:
        return result("no_action", "cancelled")
    if not _SCHEMA.is_valid(asdict(proposal)):
        return result("reject", "invalid_schema")
    if proposal.intent == "NO_ACTION":
        return result("no_action", "negated_action")
    if proposal.intent == "OOS":
        return result("reject", "unsupported")
    if proposal.workspace_version != current_workspace_version:
        return result("reject", "stale_state")
    if hard_check_failure:
        return result("reject", hard_check_failure)

    required = _REQUIRED[proposal.intent]
    arguments = asdict(proposal.arguments)
    provided = {field for field, value in arguments.items() if value is not None}
    allowed = required
    if allow_copy_move_new_name and proposal.intent in {"COPY_FILE", "MOVE_FILE"}:
        allowed = required | {"new_name"}
    if not provided <= allowed or any(not arguments[field].strip() for field in provided):
        return result("reject", "invalid_schema")

    # NLU permits CREATE_FOLDER without a spoken destination. Do not invent
    # a default path or turn a complete parse into execution permission.
    if (proposal.intent == "CREATE_FOLDER" and proposal.resolution_status == "complete"
            and provided == {"new_name"}):
        if clarification_turns >= 2:
            return result("reject", "clarification_limit")
        return result("clarify", "destination_required",
                      clarification_field="destination_id")

    if proposal.resolution_status in {"missing_fields", "ambiguous"}:
        if clarification_turns >= 2:
            return result("reject", "clarification_limit")
        if proposal.resolution_status == "ambiguous":
            if not proposal.ambiguities:
                return result("reject", "invalid_schema")
            ambiguity = proposal.ambiguities[0]
            if ambiguity.field not in required - provided:
                return result("reject", "invalid_schema")
            return result("clarify", "ambiguous_entity",
                          clarification_field=ambiguity.field,
                          candidate_options=list(ambiguity.candidate_ids))
        if not proposal.missing_fields:
            return result("reject", "invalid_schema")
        field = proposal.missing_fields[0]
        if field not in required - provided:
            return result("reject", "invalid_schema")
        return result("clarify", "missing_field", clarification_field=field)

    if proposal.resolution_status != "complete" or not required <= provided:
        return result("reject", "invalid_schema")
    if checked_fingerprint != fingerprint:
        return result("reject", "hard_checks_required")
    return result("accept", "rules_fallback",
                  requires_confirmation=proposal.intent in _MUTATIONS)
