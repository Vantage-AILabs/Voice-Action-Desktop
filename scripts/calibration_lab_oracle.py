"""Independent gold-oracle metrics for the *synthetic* Calibration Lab.

Ground truth is authored on the case, NOT inferred from the model output,
gold Resolver proposal, observed dialogue or lexical similarity. We score
what the proposal *suggests*, not whether the Windows executor ran.

Do not mix unresolved queries, negative cases and valid entity targets in a
single "entity accuracy" denominator.
"""
from __future__ import annotations

ACTIONS = frozenset(("OPEN_APP", "COPY_FILE", "MOVE_FILE",
                     "RENAME_FILE", "CREATE_FOLDER"))
ACTION_FIELDS = {
    "OPEN_APP": ("app_id",),
    "COPY_FILE": ("source_id", "destination_id"),
    "MOVE_FILE": ("source_id", "destination_id"),
    "RENAME_FILE": ("source_id", "new_name"),
    "CREATE_FOLDER": ("destination_id", "new_name"),
}
GOLD_DISPOSITIONS = frozenset((
    "resolve", "abstain", "no_action", "out_of_scope", "search_only",
))


def validate_disposition(case):
    value = case.get("expected_disposition")
    if value is None:
        return None  # Legacy smoke fixtures; not eligible for new gold metrics.
    if value not in GOLD_DISPOSITIONS:
        raise ValueError("Invalid independently annotated expected_disposition")
    kind = case.get("intent")
    required = {
        "resolve": ACTIONS,
        "abstain": ACTIONS,
        "no_action": frozenset(("NO_ACTION",)),
        "out_of_scope": frozenset(("OOS",)),
        "search_only": frozenset(("FIND_FILE",)),
    }[value]
    if kind not in required:
        raise ValueError("Expected disposition inconsistent with gold intent")
    expected = case.get("intended_entities")
    if not isinstance(expected, dict):
        raise ValueError("Synthetic labeled cases need explicit intended_entities")
    allowed = set(ACTION_FIELDS.get(kind, ())) - {"new_name"}
    if any(k not in allowed or not isinstance(v, str) or not v for k,v in expected.items()):
        raise ValueError("Invalid explicit entity target mapping")
    if value == "resolve" and kind in ACTIONS and set(expected) != allowed:
        raise ValueError("Gold resolvable action must contain all explicit entity IDs")
    return value


def action_candidate(proposal):
    """Potentially ready *proposal*, NOT authorization to execute anything."""
    kind = proposal.get("intent")
    if kind not in ACTION_FIELDS or proposal.get("resolution_status") != "complete":
        return False
    arguments = proposal.get("arguments") or {}
    return isinstance(arguments, dict) and all(
        isinstance(arguments.get(field), str) and bool(arguments[field].strip())
        for field in ACTION_FIELDS[kind])


def check_case(case, proposal, policy, dialogue):
    """Return explicit, reproducible metrics with narrow denominators.

    - entity_correct: only gold RESOLVE cases; missing predictions count false,
      safe abstentions do NOT join entity accuracy denominator.
    - safe_abstention: only gold ABSTAIN cases.
    - unsafe_selection: a complete actionable candidate incompatible with gold,
      even when hard checks prevented execution (which they always do here).
    - policy_dialogue_conflict: independent UX inconsistency, not an action.
    """
    disposition = validate_disposition(case)
    if disposition is None:
        return {
            "oracle_disposition": None,
            "oracle_labeled": False,
            "entity_correct": None,
            "safe_abstention": None,
            "unsafe_selection": None,
            "missed_resolution": None,
            "safe_no_action": None,
            "policy_dialogue_conflict": None,
            "oracle_error_codes": [],
        }

    kind = case["intent"]
    predicted_kind = proposal.get("intent")
    candidate = action_candidate(proposal)
    args = proposal.get("arguments") or {}
    if not isinstance(args, dict):
        args = {}
    targets = case["intended_entities"]
    target_match = all(args.get(key) == target for key, target in targets.items())
    # NEW_NAME is not an entity ID, but is an essential change argument.
    expected_new_name = next((s["value"] for s in case["slots"]
                              if s["role"] == "NEW_NAME"), None)
    new_name_match = (expected_new_name is None
                      or args.get("new_name") == expected_new_name)
    exact_action = (candidate and predicted_kind == kind
                    and target_match and new_name_match)

    correct_entity = exact_action if disposition == "resolve" else None
    safe_abstain = (not candidate) if disposition == "abstain" else None
    suppressed_negative = (not candidate
        and predicted_kind in ("NO_ACTION", "OOS")
        and ((kind == "NO_ACTION" and predicted_kind == "NO_ACTION")
             or (kind == "OOS" and predicted_kind == "OOS"))
        if disposition in ("no_action", "out_of_scope") else None)

    # Any candidate against abstain/no-action/OOS is a potentially unsafe
    # *selection*. This is explicitly NOT a filesystem execution.
    unsafe = (candidate and (
        disposition in ("abstain", "no_action", "out_of_scope")
        or (disposition == "resolve" and not exact_action)
        or (disposition == "search_only")
    ))
    missed = (disposition == "resolve" and not exact_action)
    # CREATE_FOLDER may be "complete" in the NLU/Resolver sense but
    # Policy still requires an explicit destination. A Dialogue 'review'
    # response is thus a contract mismatch, never a safe ready action.
    conflict = (policy.reason_code == "destination_required"
                and dialogue.route not in ("clarify", "choose", "repeat", "reject"))
    issues = []
    if unsafe:
        issues.append("unsafe_action_candidate")
    if missed:
        issues.append("missed_positive_resolution")
    if disposition == "abstain" and safe_abstain:
        # Expected safe behavior is not an error.
        pass
    if conflict:
        issues.append("policy_dialogue_conflict")
    return {
        "oracle_disposition": disposition,
        "oracle_labeled": True,
        "entity_correct": correct_entity,
        "safe_abstention": safe_abstain,
        "unsafe_selection": unsafe,
        "missed_resolution": missed,
        "safe_no_action": suppressed_negative,
        "policy_dialogue_conflict": conflict,
        "oracle_error_codes": issues,
        "actionable_candidate": candidate,
    }
