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


def observe(models, workspace, asr):
    if 'verifier' not in models.loaded:
        raise SafetyError('Load the V3.3 verifier release before interpreting commands')
    nlu = UnifiedNLURuntime(Resolver(workspace.registry), qwen=models.loaded.get('qwen'),
                            distilbert=models.loaded.get('distilbert'))
    scorer = models.scorer(workspace.registry)
    return ResearchPipelineV33(DesktopDryRun(nlu, scorer), scorer).run_asr(asr)


class DesktopService:
    def __init__(self, models, config, *, executor_factory=ConfirmedExecutor):
        self.models, self.config = models, config
        self.executor_factory = executor_factory
        self.executor = None

    def cancel(self):
        if self.executor:
            self.executor.cancel_all()
        self.executor = None

    def prepare(self, text=None, asr=None):
        self.cancel()
        workspace = Workspace(self.config['roots'], self.config['apps'])
        if workspace.truncated:
            raise SafetyError('Workspace exceeds 10,000 entries; approve a smaller root')
        asr = asr or ASRResult('0.1', uuid.uuid4().hex, text, 'ok', 'desktop-manual-text', 0.0)
        result = observe(self.models, workspace, asr)
        proposal = result.get('action_proposal')
        response = {'observation': result, 'review': None}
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
            return response
        self.executor = executor
        response['review'] = review.preview()
        return response

    def execute(self, token, phrase):
        if not self.executor:
            return {'status': 'blocked', 'reason': 'Prepare and review a command first'}
        result = self.executor.execute(token, phrase)
        self.cancel()
        return result
