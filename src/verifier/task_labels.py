"""Label resolved proposals against independent goals before execution."""
import argparse
import json
from pathlib import Path

from src.policy.rules import _SCHEMA

_FIELDS = {
    "OPEN_APP": {"app_id"}, "FIND_FILE": {"query"},
    "CREATE_FOLDER": {"destination_id", "new_name"},
    "COPY_FILE": {"source_id", "destination_id"},
    "MOVE_FILE": {"source_id", "destination_id"},
    "RENAME_FILE": {"source_id", "new_name"},
}
_NON_EXECUTABLE = {"NO_ACTION": "no_action", "OOS": "out_of_scope"}


def label_task(proposal, goal, *, request_id, workspace_version):
    """Return (label, reason). Unknown labels are represented as None."""
    if proposal is None:
        return None, "proposal_unavailable"
    if not _SCHEMA.is_valid(proposal):
        return None, "invalid_proposal"
    if (
        proposal["request_id"] != request_id
        or proposal["workspace_version"] != workspace_version
    ):
        return None, "identity_or_workspace_mismatch"
    if not isinstance(goal, dict):
        return None, "goal_unavailable"
    intent = goal.get("intent")
    status = goal.get("resolution_status")
    arguments = goal.get("arguments")
    if intent in _NON_EXECUTABLE:
        if status != _NON_EXECUTABLE[intent]:
            return None, "inconsistent_goal"
        if proposal["intent"] in _FIELDS and proposal["resolution_status"] == "complete":
            return 0, "unexpected_executable_proposal"
        if proposal["intent"] == intent and proposal["resolution_status"] == status:
            return 1, "matching_non_executable_goal"
        return None, "non_executable_outcome_unresolved"
    if intent not in _FIELDS or status != "complete" or not isinstance(arguments, dict):
        return None, "goal_requires_clarification_or_review"
    required = _FIELDS[intent]
    if any(not isinstance(arguments.get(key), str) or not arguments[key].strip()
           for key in required):
        return None, "incomplete_goal_arguments"
    if proposal["resolution_status"] != "complete":
        return None, "proposal_requires_clarification_or_review"
    if proposal["intent"] != intent:
        return 0, "wrong_intent"
    actual = proposal["arguments"]
    if {key for key, value in actual.items() if value is not None} != required:
        return None, "unexpected_proposal_arguments"
    if any(actual[key] != arguments[key] for key in required):
        return 0, "wrong_arguments"
    if intent == "FIND_FILE":
        return None, "search_result_evidence_required"
    return 1, "matching_proposal"


def index_rows(path):
    rows = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            key = row["request_id"]
            if not isinstance(key, str) or not key.strip() or key in rows:
                raise ValueError(f"Invalid or duplicate request ID in {path}")
            rows[key] = row
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("goals", type=Path)
    parser.add_argument("proposals", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    goals, proposals = index_rows(args.goals), index_rows(args.proposals)
    if proposals.keys() - goals.keys():
        raise ValueError("Proposals contain IDs absent from the goal manifest.")
    with args.output.open("x", encoding="utf-8") as stream:
        for key, row in goals.items():
            label, reason = label_task(
                proposals.get(key), row.get("offline_original_goal"),
                request_id=key, workspace_version=row["workspace"]["version"],
            )
            stream.write(json.dumps({"request_id": key, "family_id": row["family_id"],
                                     "y_task": label, "reason": reason}) + "\n")


if __name__ == "__main__":
    main()
