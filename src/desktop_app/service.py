"""Daily command orchestration. Model Lab never obtains an executor."""
from __future__ import annotations
from dataclasses import asdict
import uuid
from src.integration.dry_run import DesktopDryRun
from src.nlu.unified_runtime import UnifiedNLURuntime
from src.resolver.er_runtime import Resolver
from src.shared.contracts import ASRResult
from v33_integration.pipeline import ResearchPipelineV33
from .workspace import Workspace, SafetyError
from .executor import ConfirmedExecutor


def observe(models, workspace, asr, *, nlu_mode='primary_fallback'):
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

    def cancel(self):
        if self.executor:
            self.executor.cancel_all()
        self.executor = None
        self.last_trace = None

    def prepare(self, text=None, asr=None):
        self.cancel()
        workspace = Workspace(self.config['roots'], self.config['apps'])
        if workspace.truncated:
            raise SafetyError('Workspace exceeds 10,000 entries; approve a smaller root')
        asr = asr or ASRResult('0.1', uuid.uuid4().hex, text, 'ok', 'desktop-manual-text', 0.0)
        mode = self.config.get('nlu_mode', 'primary_fallback')
        result = observe(self.models, workspace, asr, nlu_mode=mode)
        proposal = result.get('action_proposal')
        trace = _session_trace(result, mode=mode)
        self.last_trace = trace
        response = {'observation': result, 'review': None, 'trace': trace}
        # Comparison mode never produces an executable proposal, including when
        # a backend returns an apparently complete high-scoring candidate.
        if mode == 'compare_no_execute':
            return response
        if not proposal or proposal['intent'] in {'NO_ACTION', 'OOS'}:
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
