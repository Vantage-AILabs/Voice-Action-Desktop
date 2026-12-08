"""Read-only, context-aware file/folder suggestions for V2 clarification.

This only ranks names from the *approved* Workspace registry. A suggestion is
not an entity resolution, an OS permission, or evidence that the speech was
transcribed correctly. No fuzzy candidate may advance without a user choice,
fresh proposal/workspace checks, and a separate explicit action confirmation.
"""
from __future__ import annotations

from difflib import SequenceMatcher
from pathlib import Path
import re

from src.integration.decision_engine import Candidate
from src.resolver.er_runtime import WRatio, normalize

_FIELD_ROLE_AND_TYPE = {
    'source_id': ('SOURCE', 'file'),
    'destination_id': ('DESTINATION', 'folder'),
}
def workspace_choices(workspace, field):
    if field not in _FIELD_ROLE_AND_TYPE:
        return ()
    kind = _FIELD_ROLE_AND_TYPE[field][1]
    rows = (r for r in workspace.registry.records if r['entity_type'] == kind)
    return tuple(Candidate(r['entity_id'], r['name'], r['canonical_location'])
                 for r in sorted(rows, key=lambda r: (r['name'].casefold(),
                                                       r['canonical_location'].casefold())))


_MIN_LEXICAL_SIMILARITY = 0.72  # suggestion-only, not an acceptance threshold


def contextual_candidates(workspace, observation: dict, field: str) -> tuple[Candidate, ...]:
    """Recommend up to ten bounded, typed, real registered entities.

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
    if len(mentions) == 1 and isinstance(mentions[0], str):
        mention = normalize(mentions[0])
    else:
        mention = ""
    if not mention or mention in {"file", "folder", "the file", "the folder"}:
        transcript = (observation.get('asr_result') or {}).get('recognized_text') or ""
        # Recover a ranking hint only for an already recognized file operation.
        # This hint never fills an argument or grants execution.
        verbs = {'COPY_FILE': 'copy', 'MOVE_FILE': 'move', 'RENAME_FILE': 'rename'}
        verb = verbs.get(proposal.get('intent'))
        if verb and role == 'SOURCE':
            match = re.fullmatch(rf'{verb}\s+(.+?)(?:\s+(?:to|into|as)\s+.+)?[.!]?',
                                 transcript.strip(), re.IGNORECASE)
            if match:
                mention = normalize(match[1])
    mention = re.sub(r'^(?:the\s+)?(?:file|folder)\s+', '', mention)
    if mention in {"file", "folder", "the file", "the folder", "it", "this", "that"}:
        return ()
    if len(mention) < 3:
        return ()
    # Rank basenames so a folder named Reports cannot make unrelated files
    # inside it look relevant. Include the stem for extensionless speech.
    word = re.compile(rf'(?<!\w){re.escape(mention)}(?!\w)')
    scores = {}
    for record in workspace.registry.records:
        if record['entity_type'] != entity_type:
            continue
        filename = normalize(record['name'])
        score = WRatio(mention, filename) / 100.0
        if entity_type == 'file' and '.' not in mention:
            stem = normalize(Path(record['name']).stem)
            score = max(score, SequenceMatcher(None, mention, stem).ratio())
            if word.search(stem):
                score = max(score, 0.91)
        if score >= _MIN_LEXICAL_SIMILARITY:
            scores[record['entity_id']] = score

    candidates = []
    for entity_id, similarity in sorted(
            scores.items(), key=lambda pair: (-pair[1], pair[0])):
        if similarity < _MIN_LEXICAL_SIMILARITY:
            continue
        record = workspace.registry.by_id.get(entity_id)
        if not record or record.get('entity_type') != entity_type:
            continue
        # A registry alias alone is not proof of filesystem presence. Recheck
        # the lexical path against approved roots, link rules and current type.
        # Reject any injected or deleted candidate rather than displaying it
        # as a real available file/folder.
        try:
            path = workspace.entity_path(entity_id, entity_type)
        except (ValueError, OSError, KeyError, TypeError):
            continue
        candidates.append(Candidate(entity_id, record['name'], str(path)))
        if len(candidates) == 10:
            break
    return tuple(candidates)
