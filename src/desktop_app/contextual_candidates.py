"""Read-only, context-aware file/folder suggestions for V2 clarification.

This only ranks names from the *approved* Workspace registry. A suggestion is
not an entity resolution, an OS permission, or evidence that the speech was
transcribed correctly. No fuzzy candidate may advance without a user choice,
fresh proposal/workspace checks, and a separate typed action confirmation.
"""
from __future__ import annotations

from src.integration.decision_engine import Candidate
from src.resolver.er_runtime import Resolver, normalize

_FIELD_ROLE_AND_TYPE = {
    'source_id': ('SOURCE', 'file'),
    'destination_id': ('DESTINATION', 'folder'),
}
_MIN_LEXICAL_SIMILARITY = 0.72  # suggestion-only, not an acceptance threshold


def contextual_candidates(workspace, observation: dict, field: str) -> tuple[Candidate, ...]:
    """Recommend up to five bounded, typed, real registered entities.

    Ranks from local approved-root filenames only, never from arbitrary OS
    paths. Requires the parser to have extracted a specific unresolved mention;
    missing spoken slots must still prompt for the actual name.
    """
    if field not in _FIELD_ROLE_AND_TYPE or not isinstance(observation, dict):
        return ()
    proposal = observation.get('action_proposal') or {}
    if (proposal.get('workspace_version') != workspace.registry.workspace_version
            or field not in proposal.get('missing_fields', [])
            or proposal.get('arguments', {}).get(field) is not None):
        return ()
    role, entity_type = _FIELD_ROLE_AND_TYPE[field]
    nlu = (observation.get('nlu_result') or {}).get('nlu') or {}
    slots = nlu.get('slots') or []
    mentions = [slot.get('value') for slot in slots
                if isinstance(slot, dict) and slot.get('role') == role]
    if len(mentions) != 1 or not isinstance(mentions[0], str):
        return ()
    mention = normalize(mentions[0])
    if len(mention) < 3:
        return ()
    candidates = []
    # The existing rapidfuzz-backed Resolver ranks both canonical names and
    # explicitly registered aliases; its scores are not probabilities.
    for item in Resolver(workspace.registry).rank(mention, entity_type, k=5):
        if item['exact_alias'] or item['score'] < _MIN_LEXICAL_SIMILARITY:
            continue
        record = workspace.registry.by_id.get(item['entity_id'])
        if not record or record.get('entity_type') != entity_type:
            continue
        # A registry alias alone is not proof of filesystem presence. Recheck
        # the lexical path against approved roots, link rules and current type.
        # Reject any injected or deleted candidate rather than displaying it
        # as a real available file/folder.
        try:
            path = workspace.entity_path(item['entity_id'], entity_type)
        except (ValueError, OSError, KeyError, TypeError):
            continue
        candidates.append(Candidate(item['entity_id'], record['name'], str(path)))
    return tuple(candidates)
