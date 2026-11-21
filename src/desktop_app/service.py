"""Daily command orchestration. Model Lab never obtains an executor."""
from __future__ import annotations
from dataclasses import asdict
import uuid
from src.integration.decision_engine import assess_dialogue, DialogueDecision
from src.integration.dialogue_manager import DialogueManager
from src.integration.dry_run import DesktopDryRun, _adapt_proposal
from src.policy.rules import decide
from src.nlu.unified_runtime import UnifiedNLURuntime, V3_DEFAULT_NLU_MODE, normalize_v3_daily_mode
from src.resolver.er_runtime import Resolver
from src.shared.contracts import ASRResult
from v33_integration.pipeline import ResearchPipelineV33
from .workspace import Workspace, SafetyError
from .executor import ConfirmedExecutor
from .clarification import complete_proposal
from .clarification_reverification import research_rescore_clarification
from .contextual_candidates import contextual_candidates
from .verifier_evidence import inspect_workspace_proposal
from .verifier_diagnostics import explain_verifier


def observe(models, workspace, asr, *, nlu_mode=V3_DEFAULT_NLU_MODE):
    nlu = UnifiedNLURuntime(Resolver(workspace.registry), qwen=models.loaded.get('qwen'),
                            distilbert=models.loaded.get('distilbert'), mode=nlu_mode)
    if nlu_mode == 'compare_no_execute':
        # Comparison never requests a verifier, builds an executor, or returns
        # a selected action proposal. It can run while Verifier is unloaded.
        return DesktopDryRun(nlu, None).run_asr(asr)
    if 'verifier' not in models.loaded:
        raise SafetyError('Load the V3.3 verifier release before interpreting commands')
    scorer = models.scorer(workspace.registry)
    return ResearchPipelineV33(DesktopDryRun(nlu, scorer), scorer).run_asr(asr)


def _with_contextual_suggestions(decision: DialogueDecision, workspace, observed):
    """Offer approximate file/folder names ONLY as bound user choices.

    Missing transcript slots and ordinary ambiguous-exact paths retain their
    previous behavior. No ranked candidate is inserted into the proposal.
    """
    if (decision.route != 'clarify'
            or decision.reason_code != 'required_field_unresolved'):
        return decision
    candidates = contextual_candidates(workspace, observed, decision.clarification_field)
    if not candidates:
        return decision
    question = (decision.question or 'Which item did you mean?') + (
        ' Possible names in approved folders (approximate spelling only).'
        ' Say the option number; nothing will execute automatically.')
    return DialogueDecision(
        decision.request_id, decision.proposal_fingerprint,
        decision.workspace_version, 'choose',
        'contextual_approximate_candidates_require_selection', question,
        decision.clarification_field, candidates)


def _session_trace(observed, *, mode):
    """Privacy-aware in-memory diagnostics, not a disk log or OS permission.

    The caller owns the source text and paths; no trace is persisted or sent
    externally. We record parser error types, never exception messages.
    """
    nlu = observed.get('nlu_result') or {}
    proposal = observed.get('action_proposal') or {}
    verifier = observed.get('verifier_result') or {}
    parsed = observed.get('parse_result') or {}
    decision = observed.get('decision') or {}
    research = observed.get('research_v33') or {}
    return {
        'trace_version': 'v2.1', 'storage': 'session_memory_only',
        'request_id': observed.get('request_id'),
        'asr': observed.get('asr_result'),
        'nlu': {'mode': mode, 'selected_backend': nlu.get('backend'),
                'loaded': nlu.get('backend_availability', {}),
                'attempts': nlu.get('backend_attempts', []),
                'previous_backend_errors': nlu.get('previous_backend_errors', []),
                'intent': (nlu.get('nlu') or {}).get('intent'),
                'slots': (nlu.get('nlu') or {}).get('slots', []),
                'aligned_spans': parsed.get('slot_spans', []),
                'parse_status': parsed.get('status'),
                'next_step': nlu.get('next_step'),
                'comparison': nlu.get('comparison', [])},
        'resolver': {'status': proposal.get('resolution_status'),
                     'missing_fields': proposal.get('missing_fields', []),
                     'ambiguities': proposal.get('ambiguities', []),
                     'arguments': proposal.get('arguments'),
                     'evidence': observed.get('resolver_evidence')},
        'verifier': {'state': observed.get('verifier_state'),
                     'status': verifier.get('status'),
                     'q_sem': verifier.get('q_sem'),
                     'q_task': verifier.get('q_task'),
                     'task_head_validated': verifier.get('task_head_validated'),
                     'task_head_enabled': verifier.get('task_head_enabled', False),
                     'task_head_synthetic_evaluated': verifier.get('task_head_synthetic_evaluated', False),
                     'validation_scope': verifier.get('validation_scope', 'none'),
                     'missing_mask': verifier.get('missing_mask'),
                     'calibration_id': verifier.get('calibration_id'),
                     'model_id': verifier.get('model_id')},
        'policy': {'route': decision.get('route'),
                   'reason_code': decision.get('reason_code'),
                   'research_route': research.get('route'),
                   'research_reason': research.get('reason_code'),
                   'execution_authorized': False},
        'execution': {'status': 'not_executed'},
    }


class DesktopService:
    def __init__(self, models, config, *, executor_factory=ConfirmedExecutor):
        self.models, self.config = models, config
        self.executor_factory = executor_factory
        self.executor = None
        self.last_trace = None
        # Bounded time per clarification question; manual Windows review and
        # reading long candidate paths need more than the original 60 seconds.
        # Each follow-up question starts a fresh timer, and the proposal is
        # still revalidated against current workspace before any preview.
        self.dialogue = DialogueManager(ttl_seconds=180, max_attempts=2)
        self.pending_question = None

    def cancel(self):
        if self.executor:
            self.executor.cancel_all()
        self.executor = None
        self.last_trace = None
        self.dialogue.cancel()
        self.pending_question = None

    def prepare(self, text=None, asr=None):
        self.cancel()
        workspace = Workspace(self.config['roots'], self.config['apps'])
        if workspace.truncated:
            raise SafetyError('Workspace exceeds 10,000 entries; approve a smaller root')
        asr = asr or ASRResult('0.1', uuid.uuid4().hex, text, 'ok', 'desktop-manual-text', 0.0)
        # Legacy primary_fallback config never silently activates T36 in V3.
        mode = normalize_v3_daily_mode(self.config.get('nlu_mode'))
        result = observe(self.models, workspace, asr, nlu_mode=mode)
        proposal = result.get('action_proposal')
        snapshot = inspect_workspace_proposal(workspace, proposal)
        verification = explain_verifier(result, snapshot)
        trace = _session_trace(result, mode=mode)
        trace['read_only_os_snapshot'] = snapshot
        trace['verification_diagnostics'] = verification
        self.last_trace = trace
        response = {'observation': result, 'review': None, 'trace': trace,
                    'read_only_os_snapshot': snapshot, 'verification': verification}
        # Comparison mode never produces an executable proposal, including when
        # a backend returns an apparently complete high-scoring candidate.
        if mode == 'compare_no_execute':
            return response
        if not proposal or proposal['intent'] in {'NO_ACTION', 'OOS'}:
            return response
        incomplete = proposal.get('resolution_status') in {'missing_fields', 'ambiguous'}
        destination_needed = (
            proposal.get('intent') == 'CREATE_FOLDER'
            and proposal.get('arguments', {}).get('destination_id') is None)
        if incomplete or destination_needed:
            registry = {'workspace_version': workspace.registry.workspace_version,
                        'entities': workspace.registry.records}
            decision = assess_dialogue(result, registry=registry)
            decision = _with_contextual_suggestions(decision, workspace, result)
            if destination_needed and not incomplete:
                fingerprint = (result.get('decision') or {}).get('proposal_fingerprint')
                decision = DialogueDecision(
                    proposal['request_id'], fingerprint or '', proposal['workspace_version'],
                    'clarify', 'create_folder_destination_required',
                    'Which approved folder should contain the new folder?',
                    'destination_id')
            if decision.route in {'choose', 'clarify'}:
                reply = self.dialogue.begin(decision)
                if reply.status == 'awaiting_reply':
                    self.pending_question = {
                        'asr': asr, 'mode': mode,
                        'request_id': proposal['request_id'],
                        'fingerprint': decision.proposal_fingerprint,
                        'original_fingerprint': decision.proposal_fingerprint,
                        'answers': [],
                        'field': decision.clarification_field,
                        'decision': decision,
                    }
                    response['dialogue'] = reply.to_dict()
                    response['candidates'] = [
                        {'number': i + 1, 'entity_id': item.entity_id,
                         'name': item.name, 'detail': item.detail}
                        for i, item in enumerate(decision.candidates)]
                    trace['execution'] = {'status': 'awaiting_clarification',
                                          'reason': decision.reason_code}
                    return response
            # Never run a preflight on an unresolved proposal.
            response['clarification'] = decision.reason_code
            trace['execution'] = {'status': 'blocked_unresolved'}
            return response
        # A failed local read-only snapshot cannot advance to a review; a
        # successful snapshot does NOT authorize execution and must be repeated
        # under the executor's native checks and exact typed confirmation.
        if snapshot['status'] != 'snapshot_passed':
            response['clarification'] = snapshot['reason_code']
            trace['execution'] = {'status': 'blocked_read_only_preflight',
                                  'reason_code': snapshot['reason_code']}
            return response
        # No research route or numeric threshold grants authority. A separate
        # deterministic OS preflight plus exact user confirmation is mandatory.
        executor = self.executor_factory(workspace)
        try:
            review = executor.prepare(proposal)
        except (ValueError, OSError) as exc:
            response['clarification'] = str(exc)
            response['candidates'] = [r for r in workspace.registry.records if r['entity_type'] != 'app'][:100]
            trace['execution'] = {'status': 'requires_clarification',
                                  'reason': type(exc).__name__}
            return response
        self.executor = executor
        response['review'] = review.preview()
        trace['execution'] = {'status': 'awaiting_manual_confirmation',
                              'preview_available': True}
        return response

    def answer_clarification(self, text):
        """Consume an answer only for its original, still-current request.

        An answer never calls execute(). The complete action receives a new
        deterministic preflight and a fresh human confirmation.
        """
        pending = self.pending_question
        if pending is None:
            return {'status': 'blocked', 'reason': 'No clarification pending',
                    'review': None}
        if not isinstance(text, str) or len(text) > 255:
            self.cancel()
            return {'status': 'blocked', 'reason': 'Invalid clarification answer',
                    'review': None}
        try:
            workspace = Workspace(self.config['roots'], self.config['apps'])
            if workspace.truncated:
                raise ValueError('workspace_too_large')
            reply = self.dialogue.reply(
                text, request_id=pending['request_id'],
                proposal_fingerprint=pending['fingerprint'],
                current_workspace_version=workspace.registry.workspace_version)
            if reply.status == 'awaiting_reply':
                return {'status': 'awaiting_reply', 'review': None,
                        'dialogue': reply.to_dict(),
                        'candidates': [
                            {'number': i+1, 'entity_id': x.entity_id, 'name': x.name,
                             'detail': x.detail}
                            for i, x in enumerate(pending['decision'].candidates)]}
            if reply.status not in {'revalidate', 'reparse'}:
                self.cancel()
                return {'status': reply.status, 'reason': reply.reason_code,
                        'review': None}
            # Re-infer against the *current* registry. Nondeterministic, changed
            # or stale original intent/proposal -> fail closed, no preview.
            fresh = observe(self.models, workspace, pending['asr'],
                            nlu_mode=pending['mode'])
            new_decision = fresh.get('decision') or {}
            if (new_decision.get('proposal_fingerprint') != pending['original_fingerprint']
                    or fresh.get('request_id') != pending['request_id']):
                raise ValueError('original_proposal_changed_on_revalidation')
            original = fresh.get('action_proposal')
            if not isinstance(original, dict):
                raise ValueError('original_proposal_unavailable')
            answers = [*pending['answers'], {
                'field': pending['field'],
                'selected_entity_id': reply.selected_entity_id,
                'answer_text': reply.clarified_text,
                # Candidate IDs are bound to the *original* pending dialogue;
                # revalidate them independently against fresh contextual rank.
                'suggested_ids': tuple(
                    c.entity_id for c in pending['decision'].candidates)
                    if pending['decision'].reason_code ==
                       'contextual_approximate_candidates_require_selection' else (),
            }]
            revised = original
            for item in answers:
                originally_offered = set(item.get('suggested_ids', ()))
                fresh_candidates = contextual_candidates(
                    workspace, fresh, item['field']) if originally_offered else ()
                bound_suggestions = tuple(
                    c.entity_id for c in fresh_candidates
                    if c.entity_id in originally_offered)
                revised = complete_proposal(
                    workspace, revised, item['field'],
                    selected_entity_id=item['selected_entity_id'],
                    answer_text=item['answer_text'],
                    suggested_entity_ids=bound_suggestions, allow_partial=True)
            if revised['resolution_status'] in {'ambiguous', 'missing_fields'}:
                if len(answers) >= 2:
                    raise ValueError('clarification_turn_limit_restate_complete_command')
                revised_observation = dict(fresh)
                revised_observation['action_proposal'] = revised
                revised_observation['decision'] = asdict(decide(
                    _adapt_proposal(revised),
                    current_workspace_version=workspace.registry.workspace_version,
                    checked_fingerprint=None))
                reg = {'workspace_version': workspace.registry.workspace_version,
                       'entities': workspace.registry.records}
                next_decision = assess_dialogue(revised_observation, registry=reg)
                # The next unresolved field may also have a trusted, ranked
                # candidate list. Use the revised proposal's bound fingerprint.
                next_decision = _with_contextual_suggestions(
                    next_decision, workspace, revised_observation)
                if next_decision.route not in {'choose', 'clarify'}:
                    raise ValueError('next_field_cannot_be_clarified')
                next_reply = self.dialogue.begin(next_decision)
                if next_reply.status != 'awaiting_reply':
                    raise ValueError('cannot_continue_clarification')
                self.pending_question = {
                    **pending, 'fingerprint': next_decision.proposal_fingerprint,
                    'field': next_decision.clarification_field,
                    'decision': next_decision, 'answers': answers,
                }
                trace = _session_trace(fresh, mode=pending['mode'])
                trace['resolver'].update({
                    'status': revised['resolution_status'],
                    'arguments': revised['arguments'],
                    'missing_fields': revised['missing_fields'],
                    'ambiguities': revised['ambiguities'],
                    'clarification_source': 'explicit_user_answer'})
                trace['verifier'].update({
                    'state': 'not_scored_after_clarification',
                    'q_sem': None, 'q_task': None, 'task_head_validated': False})
                trace['execution'] = {'status': 'awaiting_clarification',
                                      'reason': next_decision.reason_code}
                self.last_trace = trace
                return {'status': 'awaiting_reply', 'observation': fresh,
                        'review': None, 'trace': trace,
                        'dialogue': next_reply.to_dict(),
                        'candidates': [
                            {'number': i+1, 'entity_id': x.entity_id,
                             'name': x.name, 'detail': x.detail}
                            for i, x in enumerate(next_decision.candidates)]}
            snapshot = inspect_workspace_proposal(workspace, revised)
            if snapshot['status'] != 'snapshot_passed':
                raise ValueError('read_only_preflight_' + snapshot['reason_code'])
            # Stage 04: a revised proposal is NOT bound to the original R2
            # score. Try new NLU/Resolver/Verifier inference on explicit
            # clarification context, with a NEW request ID. Show the score
            # only when the fresh proposal exactly equals the selected action.
            # Failure leaves Q_sem/Q_task UNKNOWN; manual review remains safe.
            fresh_reverification = research_rescore_clarification(
                observe_fn=observe, models=self.models, workspace=workspace,
                original_asr=pending['asr'], answers=answers,
                revised=revised, mode=pending['mode'])
            executor = self.executor_factory(workspace)
            review = executor.prepare(revised)
            self.executor = executor
            trace = _session_trace(fresh, mode=pending['mode'])
            trace['resolver'].update({'status': 'complete',
                                      'arguments': revised['arguments'],
                                      'missing_fields': [],
                                      'ambiguities': [],
                                      'clarification_source': 'explicit_user_answer'})
            # Never carry the *original* verifier score into a changed action.
            new_score = fresh_reverification['verifier_result'] or {}
            trace['verifier'].update({
                'state': fresh_reverification['state'],
                'status': new_score.get('status'),
                'q_sem': new_score.get('q_sem'),
                'q_task': new_score.get('q_task'),
                'model_id': new_score.get('model_id'),
                'calibration_id': new_score.get('calibration_id'),
                'missing_mask': new_score.get('missing_mask'),
                'task_head_validated': False,
                'task_head_enabled': False,
                'validation_scope': 'composite_text_research_only_not_deployable',
                'clarification_reverification_reason': fresh_reverification['reason_code'],
                'clarification_input_provenance': fresh_reverification['input_provenance'],
            })
            trace['policy'].update({'route': 'manual_review_required',
                                    'reason_code': 'clarified_proposal_requires_confirmation'})
            diagnostic_observation = dict(fresh_reverification['observation'] or fresh)
            if fresh_reverification['observation'] is None:
                diagnostic_observation['action_proposal'] = revised
                diagnostic_observation['verifier_result'] = None
                diagnostic_observation['verifier_state'] = 'not_scored_after_clarification'
            verification = explain_verifier(diagnostic_observation, snapshot)
            verification['clarification_reverification_reason'] = fresh_reverification['reason_code']
            verification['input_provenance'] = fresh_reverification['input_provenance']
            verification['calibration_scope'] = 'composite_text_research_only_not_real_domain'
            verification['task_head_validated'] = False
            verification['research_score_authorizes_execution'] = False
            trace['read_only_os_snapshot'] = snapshot
            trace['verification_diagnostics'] = verification
            trace['execution'] = {'status': 'awaiting_manual_confirmation',
                                  'preview_available': True}
            self.pending_question = None
            self.last_trace = trace
            return {'status': 'review_ready', 'observation': fresh,
                    'clarified_proposal': revised, 'review': review.preview(),
                    'trace': trace, 'read_only_os_snapshot': snapshot,
                    'verification': verification,
                    'clarification_reverification': {
                        'state': fresh_reverification['state'],
                        'reason_code': fresh_reverification['reason_code'],
                        'input_provenance': fresh_reverification['input_provenance'],
                        'execution_authorized': False,
                    }}
        except (ValueError, OSError) as exc:
            self.cancel()
            return {'status': 'blocked', 'reason': str(exc),
                    'review': None}

    def execute(self, token, phrase):
        if not self.executor:
            return {'status': 'blocked', 'reason': 'Prepare and review a command first'}
        result = self.executor.execute(token, phrase)
        trace = self.last_trace
        self.cancel()
        if trace is not None:
            trace['execution'] = {'status': result.get('status'),
                                  'operation': result.get('operation'),
                                  'reason_code': result.get('reason_code'),
                                  'verified_postconditions': result.get('verified_postconditions')}
            return {**result, 'trace': trace}
        return result
