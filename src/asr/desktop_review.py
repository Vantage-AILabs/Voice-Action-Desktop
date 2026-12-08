"""Versioned corrections to the text pilot; not a human-gold annotation set."""
import copy


def revise_rows(original, base):
    rows = copy.deepcopy(original)
    changes = []
    for row in rows:
        before = copy.deepcopy(row)
        state = row["workspace"]
        if row["scenario"] == "duplicate_basename":
            # Neither ambiguity candidate occupies the requested destination.
            state["folders"].append({"id": "other", "path": state["folders"][0]["path"] + "/Alternatives"})
            state["files"][1]["parent_id"] = "other"
        if row["scenario"] == "polite":
            plain = row["template"][len("Please, "):]
            if plain.startswith("i "):
                plain = "I" + plain[1:]
            else:
                plain = plain[0].upper() + plain[1:]
            row["template"] = "Please help me with this. " + plain
            slots = {span["role"]: span["text"] for span in row["slot_spans"]}
            row["reference_text"], row["slot_spans"] = base["render"](row["template"], slots)
        goal = row["offline_original_goal"]
        if row["intent"] == "FIND_FILE":
            # This pilot's authored search goal includes both report/reports.
            # No claim is made that arbitrary user queries follow this matcher.
            query = goal["arguments"]["query"].casefold()
            goal["search_relevance"] = [f["id"] for f in state["files"]
                                         if f["name"].casefold().startswith(query)]
            goal["search_relevance_policy"] = "pilot_name_prefix_casefold_v1"
        args = goal["arguments"]
        if goal["resolution_status"] != "complete":
            conditions = {"workspace_mutation": False,
                          "clarify_fields": goal["allowed_clarification_fields"]}
        else:
            conditions = {
                "OPEN_APP": {"active_app_id": args["app_id"]},
                "FIND_FILE": {"relevant_file_ids": goal["search_relevance"], "workspace_mutation": False},
                "CREATE_FOLDER": {"new_folder_parent": args["destination_id"], "new_folder_name": args["new_name"]},
                "COPY_FILE": {"source_retained": args["source_id"], "copy_parent": args["destination_id"]},
                "MOVE_FILE": {"file_id": args["source_id"], "new_parent": args["destination_id"]},
                "RENAME_FILE": {"file_id": args["source_id"], "new_name": args["new_name"]},
            }[row["intent"]]
        goal["postconditions"] = conditions
        row["draft_revision"] = "desktop-text-draft-v2"
        # Review/correction by code inspection does not constitute a human audit.
        assert row["human_reviewed"] is False
        changes.append({"request_id": row["request_id"],
                        "text_changed": before["reference_text"] != row["reference_text"],
                        "workspace_changed": before["workspace"] != state,
                        "search_relevance_changed": before["offline_original_goal"]["search_relevance"] != goal["search_relevance"]})
    audit = base["validate"](rows)
    assert not audit["shared_template_skeletons"]
    for row in rows:
        if row["scenario"] == "duplicate_basename":
            destination = row["offline_expected_proposal"]["arguments"]["destination_id"]
            # RENAME has no destination, but still benefits from separate parents.
            assert all(f["parent_id"] != destination for f in row["workspace"]["files"])
    return rows, changes, audit
