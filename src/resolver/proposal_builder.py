
# Build a Desktop ActionProposal from a checked NLU parse.
# No filesystem operations are performed here.

INTENT_REQUIREMENTS = {
    "OPEN_APP": ("APP",),
    "FIND_FILE": ("QUERY",),
    "CREATE_FOLDER": ("DESTINATION", "NEW_NAME"),
    "COPY_FILE": ("SOURCE", "DESTINATION"),
    "MOVE_FILE": ("SOURCE", "DESTINATION"),
    "RENAME_FILE": ("SOURCE", "NEW_NAME"),
    "NO_ACTION": (),
    "OOS": (),
}

SLOT_TO_FIELD = {
    "APP": "app_id",
    "SOURCE": "source_id",
    "DESTINATION": "destination_id",
    "NEW_NAME": "new_name",
    "QUERY": "query",
}

ENTITY_TYPES = {
    "APP": "APP",
    "SOURCE": "FILE",
    "DESTINATION": "FOLDER",
}

ARGUMENT_FIELDS = (
    "app_id",
    "source_id",
    "destination_id",
    "new_name",
    "query",
)


def normalize_parse(parsed, text, request_id):
    """
    Accept a Qwen extraction or a Desktop ParseResult.
    Validate spans against the observed text.
    """
    if not isinstance(parsed, dict):
        raise ValueError("Parse must be an object.")

    allowed_keys = {
        "schema_version", "request_id", "recognized_text",
        "intent", "intent_probabilities", "slots",
        "slot_spans", "missing_fields", "parser_producer",
        "status",
    }

    if set(parsed) - allowed_keys:
        raise ValueError("Unexpected parser fields.")

    if parsed.get("schema_version", "0.1") != "0.1":
        raise ValueError("Unsupported parse schema.")

    if parsed.get("request_id", request_id) != request_id:
        raise ValueError("Request ID mismatch.")

    if parsed.get("recognized_text", text) != text:
        raise ValueError("Observed text mismatch.")

    if parsed.get("status", "ok") not in {
        "ok", "missing_fields"
    }:
        raise ValueError("Failed or overlength parse cannot proceed.")

    intent = parsed.get("intent")

    if intent not in INTENT_REQUIREMENTS:
        raise ValueError("Invalid intent.")

    if "slots" in parsed and "slot_spans" in parsed:
        raise ValueError("Two competing slot lists.")

    raw_slots = parsed.get(
        "slots", parsed.get("slot_spans")
    )

    if not isinstance(raw_slots, list):
        raise ValueError("Slot list is required.")

    slots = {}
    spans = []

    for raw in raw_slots:
        if not isinstance(raw, dict):
            raise ValueError("Invalid slot object.")

        slot_type = raw.get(
            "slot_type", raw.get("type")
        )
        value = raw.get("value")
        start = raw.get("start")
        end = raw.get("end")

        if slot_type not in SLOT_TO_FIELD:
            raise ValueError("Unknown slot type.")

        if slot_type in slots:
            raise ValueError("Duplicate slot type.")

        if not isinstance(value, str) or not value.strip():
            raise ValueError("Invalid slot value.")

        if type(start) is not int or type(end) is not int:
            raise ValueError("Offsets must be integers.")

        if not 0 <= start < end <= len(text):
            raise ValueError("Invalid character offsets.")

        if text[start:end] != value:
            raise ValueError("Slot text mismatch.")

        slots[slot_type] = value
        spans.append((start, end))

    spans.sort()

    for previous, current in zip(spans, spans[1:]):
        if current[0] < previous[1]:
            raise ValueError("Overlapping slots.")

    if intent == "OOS" and slots:
        raise ValueError("OOS cannot have executable slots.")

    if intent not in {"NO_ACTION", "OOS"}:
        if set(slots) - set(INTENT_REQUIREMENTS[intent]):
            raise ValueError("Unexpected slot for intent.")

    expected_missing = (
        set(INTENT_REQUIREMENTS[intent]) - set(slots)
    )

    declared_missing = parsed.get("missing_fields")

    if declared_missing is not None:
        if (
            not isinstance(declared_missing, list)
            or len(declared_missing) != len(set(declared_missing))
            or set(declared_missing) != expected_missing
        ):
            raise ValueError("Inconsistent missing fields.")

    return intent, slots


class ActionProposalBuilder:
    def __init__(self, registry, resolver):
        self.registry = registry
        self.resolver = resolver

    def build(
        self,
        parsed,
        recognized_text,
        request_id,
        workspace_id,
        workspace_version,
    ):
        if not all(
            isinstance(value, str) and value.strip()
            for value in (
                recognized_text,
                request_id,
                workspace_id,
                workspace_version,
            )
        ):
            raise ValueError("Invalid request context.")

        intent, slots = normalize_parse(
            parsed, recognized_text, request_id
        )

        arguments = {
            field: None for field in ARGUMENT_FIELDS
        }

        missing_fields = []
        ambiguities = []
        unresolved_fields = []

        # Evidence is separate from the strict ActionProposal.
        evidence = {
            "workspace_id": workspace_id,
            "entity_lookups": [],
            "file_search_candidates": [],
        }

        if intent == "NO_ACTION":
            status = "no_action"

        elif intent == "OOS":
            status = "out_of_scope"

        else:
            for slot_type in INTENT_REQUIREMENTS[intent]:
                field = SLOT_TO_FIELD[slot_type]

                if slot_type not in slots:
                    missing_fields.append(field)
                    continue

                value = slots[slot_type]

                # New names and search strings remain literal.
                if slot_type in {"NEW_NAME", "QUERY"}:
                    arguments[field] = value
                    continue

                result = self.resolver.resolve(
                    query=value,
                    workspace_id=workspace_id,
                    workspace_version=workspace_version,
                    entity_type=ENTITY_TYPES[slot_type],
                    top_k=5,
                )

                candidates = []
                seen_ids = set()

                # Validate candidates against the approved registry.
                for candidate in result["candidates"]:
                    entity_id = candidate["entity_id"]

                    if entity_id in seen_ids:
                        continue

                    entity = self.registry.get_entity(
                        entity_id,
                        workspace_id,
                        workspace_version,
                    )

                    if (
                        entity is None
                        or entity["entity_type"]
                        != ENTITY_TYPES[slot_type]
                    ):
                        raise ValueError(
                            "Resolver returned an invalid entity."
                        )

                    candidates.append(entity_id)
                    seen_ids.add(entity_id)

                evidence["entity_lookups"].append({
                    "field": field,
                    "mention": value,
                    "method": result["match_method"],
                    "resolver_status": result["status"],
                    "candidate_ids": candidates,
                })

                # Only a unique exact registry match is
                # accepted automatically in this first version.
                if (
                    result["status"] == "unique_exact"
                    and result["match_method"] == "exact"
                    and len(candidates) == 1
                ):
                    arguments[field] = candidates[0]

                elif len(candidates) >= 2:
                    ambiguities.append({
                        "field": field,
                        "candidate_ids": candidates,
                    })

                else:
                    # Includes unknown entities and unconfirmed
                    # single fuzzy/embedding candidates.
                    unresolved_fields.append(field)

            # File search can return multiple ranked results.
            # They are not ambiguous mutation targets.
            if intent == "FIND_FILE" and arguments["query"]:
                search_result = self.resolver.resolve(
                    query=arguments["query"],
                    workspace_id=workspace_id,
                    workspace_version=workspace_version,
                    entity_type="FILE",
                    top_k=5,
                )

                evidence["file_search_candidates"] = [
                    item["entity_id"]
                    for item in search_result["candidates"]
                ]

            if unresolved_fields:
                status = "invalid"
            elif ambiguities:
                status = "ambiguous"
            elif missing_fields:
                status = "missing_fields"
            else:
                status = "complete"

        proposal = {
            "schema_version": "0.1",
            "request_id": request_id,
            "workspace_version": workspace_version,
            "intent": intent,
            "arguments": arguments,
            "resolution_status": status,
            "missing_fields": missing_fields,
            "ambiguities": ambiguities,
        }

        return {
            "proposal": proposal,
            "resolution_evidence": evidence,
        }
