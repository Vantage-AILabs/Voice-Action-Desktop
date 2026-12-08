"""Explicit V2 Verifier diagnostics; synthetic research scores never authorize OS I/O."""
from __future__ import annotations

from src.integration.v33.dual_head import FEATURE_NAMES


def explain_verifier(observation: dict, read_only_snapshot: dict | None = None) -> dict:
    """Explain absent scores, calibration scope and missing features, without guessing."""
    asr = observation.get('asr_result') or {}
    proposal = observation.get('action_proposal') or {}
    score = observation.get('verifier_result')
    state = observation.get('verifier_state', 'not_requested')
    intent = proposal.get('intent')
    snapshot = read_only_snapshot or {}
    known = isinstance(score, dict)
    mask = score.get('missing_mask') if known else None
    absent = ([FEATURE_NAMES[i] for i, missing in enumerate(mask)
               if i < len(FEATURE_NAMES) and missing]
              if isinstance(mask, list) and len(mask) == len(FEATURE_NAMES) else [])
    q_sem = score.get('q_sem') if known else None
    q_task = score.get('q_task') if known else None
    score_status = score.get('status') if known else None
    if not known:
        if state == 'not_configured':
            reason = 'verifier_model_not_configured'
        elif intent in {'NO_ACTION', 'OOS'}:
            reason = 'no_action_has_no_verifier_score'
        elif proposal.get('resolution_status') not in (None, 'complete'):
            reason = 'unresolved_proposal_not_scored'
        elif intent == 'FIND_FILE':
            reason = 'find_file_not_supported_by_v31_task_head'
        else:
            reason = 'verifier_' + str(state)
    elif q_sem is None:
        reason = 'semantic_unavailable_' + str(score_status or state)
    elif q_task is None:
        reason = ('find_file_not_supported_by_v31_task_head'
                  if intent == 'FIND_FILE' else
                  'task_unavailable_no_compatible_virtual_inventory')
    else:
        reason = 'synthetic_virtual_research_score_not_deployment_validated'

    return {
        'state': ('research_score_available' if q_sem is not None else 'not_scored'),
        'reason_code': reason,
        'producer': asr.get('asr_producer'),
        'verifier_state': state, 'score_status': score_status,
        'q_sem': q_sem, 'q_task': q_task,
        'feature_schema_version': score.get('feature_schema_version') if known else None,
        'feature_names': list(FEATURE_NAMES),
        'missing_feature_names': absent,
        'missing_feature_count': len(absent) if mask is not None else None,
        'model_id': score.get('model_id') if known else None,
        'calibration_id': score.get('calibration_id') if known else None,
        'calibration_scope': ('synthetic_full_colab_v3_both_heads'
                              if score_status == 'research_dual_calibrated'
                              and (score or {}).get('task_logit') is not None
                              and (score or {}).get('semantic_logit') is not None
                              else 'synthetic_text_virtual_inventory_v3_1_only'),
        'task_head_enabled': bool(known and score.get('task_head_enabled') is True and q_task is not None),
        'task_head_synthetic_evaluated': bool(known and score.get('task_head_synthetic_evaluated') is True),
        'validation_scope': (score.get('validation_scope', 'none') if known else 'none'),
        'task_head_validated': False,  # deployment-only legacy flag
        'deployment_validated': False,
        'research_score_authorizes_execution': False,
        'policy_promoted': False,
        'read_only_os_snapshot_status': snapshot.get('status', 'not_checked'),
        'read_only_os_snapshot_reason': snapshot.get('reason_code', 'not_checked'),
        'note': ('Local filesystem evidence is displayed separately from V3.1 '
                 'neural inputs; a snapshot is not an execution grant.'),
    }
