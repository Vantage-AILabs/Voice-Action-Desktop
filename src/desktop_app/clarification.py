"""V2 safe, explicit answers to missing or ambiguous desktop arguments.

This module is *not* an NLU parser and never executes a desktop action.
A follow-up is accepted only after the original request is rebound to a fresh
workspace and original parser result by DesktopService. No fuzzy auto-targeting.
"""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path

from src.resolver.er_runtime import INTENT_ROLES, ROLE_TO_FIELD, ROLE_TO_TYPE, validate_new_name
from src.policy.rules import _SCHEMA


_FIELD_TYPES = {'app_id': 'app', 'source_id': 'file', 'destination_id': 'folder'}


def complete_proposal(workspace, original: dict, field: str, *,
                      selected_entity_id: str | None = None,
                      answer_text: str | None = None,
                      suggested_entity_ids: tuple[str, ...] = (),
                      allow_partial: bool = False) -> dict:
    """Create a *new* proposal for a separate exact, manually confirmed preflight.

    The returned proposal has never been endorsed by the Verifier: do not
    promote old semantic/task scores to the revised action.
    """
    if not isinstance(original, dict) or original.get('workspace_version') != workspace.registry.workspace_version:
        raise ValueError('stale_workspace')
    intent = original.get('intent')
    if intent not in INTENT_ROLES or intent in {'NO_ACTION', 'OOS'}:
        raise ValueError('unsupported_intent')
    allowed = {ROLE_TO_FIELD[role] for role in INTENT_ROLES[intent]}
    if field not in allowed or field not in (*_FIELD_TYPES, 'new_name', 'query'):
        raise ValueError('invalid_clarification_field')
    args = original.get('arguments')
    if not isinstance(args, dict) or args.get(field) is not None:
        raise ValueError('field_already_resolved')
    ambiguities = original.get('ambiguities') or []
    missing = original.get('missing_fields') or []
    item = next((x for x in ambiguities if x.get('field') == field), None)
    is_implicit_destination = (intent == 'CREATE_FOLDER' and field == 'destination_id'
                               and original.get('resolution_status') == 'complete')
    if item is None and field not in missing and not is_implicit_destination:
        raise ValueError('field_not_pending')
    if selected_entity_id is not None and answer_text is not None:
        raise ValueError('multiple_answers')
    if selected_entity_id is not None:
        # The service passes options from the version-bound clarification menu.
        # The selected entity must still be registered and have the expected type.
        from_ambiguity = bool(item and
                              selected_entity_id in item.get('candidate_ids', []))
        from_suggestion = bool(
            (field in missing or item is not None or is_implicit_destination) and
            isinstance(suggested_entity_ids, (list, tuple)) and
            selected_entity_id in suggested_entity_ids)
        if not (from_ambiguity or from_suggestion):
            raise ValueError('selection_not_grounded')
        record = workspace.registry.by_id.get(selected_entity_id)
        if not record or record.get('entity_type') != _FIELD_TYPES.get(field):
            raise ValueError('selection_type_mismatch')
        if field != 'app_id':
            workspace.entity_path(selected_entity_id, _FIELD_TYPES[field])
        value = selected_entity_id
    else:
        if not isinstance(answer_text, str) or not answer_text.strip() or len(answer_text) > (4096 if field in _FIELD_TYPES else 255):
            raise ValueError('invalid_answer')
        answer = answer_text.strip()
        if field in _FIELD_TYPES:
            kind = _FIELD_TYPES[field]
            if kind != 'app' and Path(answer).is_absolute():
                matching = [record['entity_id'] for record in workspace.registry.records
                            if record['entity_type'] == kind
                            and Path(record['canonical_location']) == Path(answer)]
            else:
                matching = workspace.registry.exact_ids(answer, kind)
            if len(matching) != 1:
                raise ValueError('answer_must_identify_one_approved_entity')
            value = matching[0]
            if kind != 'app':
                workspace.entity_path(value, kind)
        elif field == 'new_name':
            if not validate_new_name(answer):
                raise ValueError('unsafe_new_name')
            value = answer
        else:
            value = answer
    revised = deepcopy(original)
    revised['arguments'][field] = value
    revised['missing_fields'] = [x for x in missing if x != field]
    revised['ambiguities'] = [x for x in ambiguities if x.get('field') != field]
    if revised['missing_fields'] or revised['ambiguities']:
        if not allow_partial:
            raise ValueError('more_clarification_required_repeat_complete_command')
        revised['resolution_status'] = (
            'ambiguous' if revised['ambiguities'] else 'missing_fields')
    else:
        revised['resolution_status'] = 'complete'
    if not _SCHEMA.is_valid(revised):
        raise ValueError('revised_proposal_invalid')
    return revised
