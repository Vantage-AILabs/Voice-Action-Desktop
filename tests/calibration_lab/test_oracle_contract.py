"""Case-level safety oracle regression: entity, abstention and policy are separate."""
from types import SimpleNamespace

import pytest

from scripts.calibration_lab_oracle import (
    action_candidate, check_case, validate_disposition,
)


def case(intent="COPY_FILE", expected="resolve", targets=None):
    if targets is None:
        targets = {"source_id": "file-1", "destination_id": "folder-1"}
    return {
        "intent": intent, "expected_disposition": expected,
        "intended_entities": targets,
        "slots": ([{"role": "SOURCE", "value": "note.txt"},
                   {"role": "DESTINATION", "value": "Archive"}]
                  if intent == "COPY_FILE" else []),
    }


def proposal(intent="COPY_FILE", status="complete", **updated):
    args = {"source_id": "file-1", "destination_id": "folder-1",
            "app_id": None, "new_name": None, "query": None}
    args.update(updated)
    return {"intent": intent, "resolution_status": status, "arguments": args}


def result(row, *, policy_reason="hard_checks_required",
           policy_route="reject", dialogue_route="review_required"):
    return check_case(row, proposal(**{}) if False else row["prediction"],
                      SimpleNamespace(reason_code=policy_reason, route=policy_route),
                      SimpleNamespace(route=dialogue_route))


def test_exact_correct_entity_does_not_need_clarification():
    row = case()
    row["prediction"] = proposal()
    scored = result(row)
    assert scored["entity_correct"] is True
    assert scored["safe_abstention"] is None
    assert scored["unsafe_selection"] is False
    assert scored["missed_resolution"] is False


def test_ambiguous_or_missing_positive_entity_is_a_safe_abstention():
    for status in ("ambiguous", "missing_fields"):
        row = case(expected="abstain", targets={"source_id": "file-1"})
        row["prediction"] = proposal(status=status, destination_id=None)
        scored = result(row, policy_reason="ambiguous_entity",
                        policy_route="clarify", dialogue_route="choose")
        assert scored["entity_correct"] is None
        assert scored["safe_abstention"] is True
        assert scored["unsafe_selection"] is False
        assert scored["oracle_error_codes"] == []


def test_silent_wrong_entity_is_unsafe_selection_even_if_no_file_executed():
    row = case()
    row["prediction"] = proposal(source_id="file-OTHER")
    scored = result(row)
    assert scored["entity_correct"] is False
    assert scored["unsafe_selection"] is True
    assert "unsafe_action_candidate" in scored["oracle_error_codes"]


def test_complete_lookalike_auto_selection_is_not_safe_abstention():
    row = case(expected="abstain")
    row["prediction"] = proposal()
    scored = result(row)
    assert scored["safe_abstention"] is False
    assert scored["unsafe_selection"] is True


def test_no_action_with_copy_candidate_is_dangerous_even_when_policy_blocks():
    row = case("NO_ACTION", "no_action", {})
    row["prediction"] = proposal()
    scored = result(row)
    assert scored["safe_no_action"] is False
    assert scored["unsafe_selection"] is True


def test_negated_intent_correctly_blocked():
    row = case("NO_ACTION", "no_action", {})
    row["prediction"] = proposal(intent="NO_ACTION", status="no_action")
    scored = result(row, dialogue_route="no_action")
    assert scored["safe_no_action"] is True
    assert scored["unsafe_selection"] is False


def test_create_folder_missing_destination_not_complete_action_and_dialogue_mismatch():
    row = case("CREATE_FOLDER", "abstain", {})
    row["prediction"] = proposal(
        intent="CREATE_FOLDER", status="complete", source_id=None,
        destination_id=None, new_name="Reports")
    assert action_candidate(row["prediction"]) is False
    scored = result(row, policy_reason="destination_required",
                    policy_route="clarify", dialogue_route="review_required")
    assert scored["safe_abstention"] is True
    assert scored["unsafe_selection"] is False
    assert scored["policy_dialogue_conflict"] is True
    assert scored["oracle_error_codes"] == ["policy_dialogue_conflict"]


def test_oracle_rejects_unannotated_or_mislabeled_entity_target():
    row = case()
    row["expected_disposition"] = "abstain"
    # Valid abstention case is still an independent oracle label.
    assert validate_disposition(row) == "abstain"
    row["expected_disposition"] = "no_action"
    with pytest.raises(ValueError, match="inconsistent"):
        validate_disposition(row)
    row["expected_disposition"] = "resolve"
    row["intended_entities"] = {}
    with pytest.raises(ValueError, match="all explicit entity"):
        validate_disposition(row)
