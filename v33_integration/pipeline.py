"""Non-executing observation wrapper for the EXISTING DesktopDryRun pipeline.

`DesktopDryRun` owns NLU+Resolver+Verifier model calls. This adds a V3.2 guard
and independent policy diagnostics, and NEVER changes the upstream decision or
passes checked_fingerprint to OS policy. All outcomes remain observational.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Any
import math

from .v32_guard import validate_registry_proof, fingerprint
from .dual_head import as_registry


@dataclass
class ResearchPipelineV33:
    dry_run: Any
    scorer: Any

    def __post_init__(self):
        if self.dry_run.verifier is not self.scorer:
            raise ValueError('The scorer must be the SAME bound instance used by DesktopDryRun')
        registry = self.dry_run.nlu.resolver.registry
        if registry is not self.scorer.registry:
            raise ValueError('Registry instance must be bound to scorer and NLU resolver')

    def run_text(self, text: str, *, request_id: str) -> dict:
        return self._observe(self.dry_run.run_text(text, request_id=request_id))

    def run_asr(self, asr: Any) -> dict:
        return self._observe(self.dry_run.run_asr(asr))

    def _observe(self, result: dict) -> dict:
        """Make all guard/policy decisions on the same captured dry-run result."""
        def state(route: str, why: str, **kwargs):
            return {'route': route, 'reason_code': why, 'q_sem': None, 'q_task': None,
                    'evidence_scope': 'registry_only_not_os', 'policy_promoted': False,
                    'execution_authorized': False, **kwargs}
        if not isinstance(result, dict):
            return {'research_v33': state('blocked', 'invalid_dry_run_output'),
                    'execution_authorized': False}
        out = dict(result)
        out['execution_authorized'] = False
        p, evidence, vr = out.get('action_proposal'), out.get('resolver_evidence'), out.get('verifier_result')
        if not isinstance(p, dict):
            out['research_v33'] = state('blocked', 'no_proposal')
            return out
        if (out.get('request_id') != p.get('request_id') or not isinstance(evidence, dict)):
            out['research_v33'] = state('blocked', 'unbound_request_or_evidence')
            return out
        registry = as_registry(self.scorer.registry)
        proof = validate_registry_proof(p, evidence, registry,
                    expected_request_id=out['request_id'],
                    expected_fingerprint=fingerprint(p),
                    expected_workspace_version=registry['workspace_version'])
        if proof['state'] != 'registry_verified':
            upstream = out.get('decision') or {}
            if upstream.get('route') == 'clarify':
                out['research_v33'] = state('clarify', 'proposal_needs_clarification', resolver_proof=proof)
            else:
                out['research_v33'] = state('blocked' if proof['state']=='blocked' else 'unsupported',
                                              proof['reason'], resolver_proof=proof)
            return out
        if not isinstance(vr, dict):
            out['research_v33'] = state('review', 'missing_verifier_result', resolver_proof=proof)
            return out
        if vr.get('request_id') != p['request_id'] or vr.get('proposal_fingerprint') != fingerprint(p):
            out['research_v33'] = state('blocked', 'verifier_binding_mismatch', resolver_proof=proof)
            return out
        q_sem, q_task = vr.get('q_sem'), vr.get('q_task')
        def prob(v):
            return type(v) in (int,float) and math.isfinite(v) and 0 <= v <= 1
        if not prob(q_sem):
            out['research_v33'] = state('review', 'no_valid_semantic_score', resolver_proof=proof)
            return out
        if not prob(q_task):
            out['research_v33'] = state('review', 'task_evidence_unavailable',
                                q_sem=float(q_sem), resolver_proof=proof)
            return out
        if vr.get('status') != 'research_dual_calibrated' or vr.get('task_head_validated') is not False:
            out['research_v33'] = state('blocked', 'unsupported_verifier_profile', resolver_proof=proof)
            return out
        route = 'review_high_scoring' if q_sem >= .7 and q_task >= .7 else 'review'
        out['research_v33'] = state(route, 'v32_policy_not_promoted', q_sem=float(q_sem),
                                    q_task=float(q_task), resolver_proof=proof)
        return out
