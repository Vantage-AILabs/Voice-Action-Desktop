"""V2 read-only *current* workspace evidence for a desktop proposal.

This is a diagnostic snapshot, never an execution grant, calibration feature,
or substitute for ConfirmedExecutor's separate native Windows handle/recheck.
The old V3.1 task head was fitted on synthetic virtual evidence, so we do
NOT feed these real OS observations into that model or emit live Q_task.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from src.policy.rules import proposal_fingerprint
from src.integration.dry_run import _adapt_proposal
from .workspace import Workspace, SafetyError, checked_path, safe_name

_MUTATIONS = {'COPY_FILE', 'MOVE_FILE', 'RENAME_FILE', 'CREATE_FOLDER'}


def _blocked(base: dict, reason: str) -> dict:
    return {**base, 'status': 'blocked', 'reason_code': reason,
            'snapshot_passed': False, 'trusted_execution_authority': False}


def inspect_workspace_proposal(workspace: Workspace, proposal: dict | None) -> dict:
    """Inspect real local paths without changing the filesystem.

    No feature here is a calibrated probability. A successful snapshot is
    advisory and MUST be revalidated by the existing executor at prepare and
    again on execute; Windows parent/source handles remain executor-owned.
    """
    base = {
        'status': 'not_eligible', 'reason_code': 'proposal_not_complete',
        'evidence_scope': 'current_local_workspace_read_only_snapshot',
        'snapshot_passed': False, 'trusted_execution_authority': False,
        'execution_authorized': False, 'proposal_fingerprint': None,
        'workspace_version': workspace.registry.workspace_version,
        'intent': None, 'checks': {},
    }
    if not isinstance(proposal, dict):
        return _blocked(base, 'no_proposal')
    base['intent'] = proposal.get('intent')
    if (proposal.get('resolution_status') != 'complete'
            or proposal.get('intent') in {'NO_ACTION', 'OOS'}):
        return base
    if proposal.get('workspace_version') != workspace.registry.workspace_version:
        return _blocked(base, 'stale_workspace_version')
    try:
        parsed = _adapt_proposal(proposal)
        base['proposal_fingerprint'] = proposal_fingerprint(parsed)
        args = proposal['arguments']
        intent = parsed.intent
        checks: dict[str, Any] = {}
        if intent == 'OPEN_APP':
            app = workspace.registry.by_id.get(args.get('app_id'))
            if not app or app.get('entity_type') != 'app' or not app.get('active', True):
                return _blocked(base, 'app_not_in_approved_registry')
            checks['app_approved_in_snapshot'] = True
            checks['installed_app_inventory_checked'] = False
        elif intent == 'FIND_FILE':
            query = args.get('query')
            if (not isinstance(query, str) or not query.strip()
                    or len(query) > 255 or any(c in query for c in '\\/:*?\x00')):
                return _blocked(base, 'unsafe_filename_query')
            checks['bounded_to_approved_roots'] = True
            checks['matches_not_enumerated_in_preflight'] = True
        elif intent in _MUTATIONS:
            source = None
            if intent != 'CREATE_FOLDER':
                source = workspace.entity_path(args['source_id'], 'file')
                if source.stat().st_size > 512 * 1024 * 1024:
                    return _blocked(base, 'source_exceeds_file_size_limit')
                checks['source_is_current_approved_file'] = True
                checks['source_single_link'] = source.stat().st_nlink == 1
                if not checks['source_single_link']:
                    return _blocked(base, 'source_is_hardlinked')
            if intent == 'RENAME_FILE':
                target = source.parent / safe_name(args['new_name'])
            else:
                dest = workspace.entity_path(args['destination_id'], 'folder')
                checks['destination_is_current_approved_folder'] = True
                target = dest / (safe_name(args['new_name']) if intent == 'CREATE_FOLDER'
                                 else source.name)
            # No creation, deletion, movement or opening of writable handles.
            target = checked_path(target, workspace.roots, exists=False)
            checks['target_inside_approved_roots'] = True
            checks['target_does_not_exist'] = not target.exists() and not target.is_symlink()
            if not checks['target_does_not_exist']:
                return _blocked({**base, 'checks': checks}, 'target_already_exists')
            if intent == 'MOVE_FILE' and source.stat().st_dev != target.parent.stat().st_dev:
                return _blocked({**base, 'checks': checks}, 'cross_volume_move_unsupported')
        else:
            return _blocked(base, 'intent_not_supported_by_read_only_snapshot')
        return {**base, 'status': 'snapshot_passed',
                'reason_code': 'read_only_snapshot_passed_recheck_required',
                'snapshot_passed': True, 'checks': checks}
    except (ValueError, OSError, KeyError, TypeError, AttributeError) as exc:
        # Do not place exception strings (filesystem paths) into diagnostics.
        return _blocked(base, 'preflight_' + type(exc).__name__)
