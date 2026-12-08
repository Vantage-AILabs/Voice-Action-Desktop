"""G3 evidence and Verifier diagnostics: no weights, downloads, or OS mutations."""
from pathlib import Path

import pytest

from src.desktop_app.workspace import Workspace
from src.desktop_app.verifier_evidence import inspect_workspace_proposal
from src.desktop_app.verifier_diagnostics import explain_verifier
from src.desktop_app.service import DesktopService
from src.integration.windows_apps import build_registry
from src.resolver.er_runtime import Resolver
from src.policy.rules import proposal_fingerprint
from src.shared.contracts import VerifierResult


def workspace_with_file(tmp_path):
    root = tmp_path / 'approved'
    root.mkdir()
    (root / 'a.txt').write_text('original', encoding='utf-8')
    (root / 'dest').mkdir()
    return root, Workspace([str(root)], build_registry([]))


def copy_proposal(workspace):
    proposal, evidence = Resolver(workspace.registry).resolve_action(
        {'intent': 'COPY_FILE', 'slots': [
            {'role': 'SOURCE', 'value': 'a.txt'},
            {'role': 'DESTINATION', 'value': 'dest'}]}, request_id='g3')
    assert proposal['resolution_status'] == 'complete'
    return proposal


def test_read_only_snapshot_sees_real_source_and_destination_but_no_authority(tmp_path):
    root, workspace = workspace_with_file(tmp_path)
    proposal = copy_proposal(workspace)
    snap = inspect_workspace_proposal(workspace, proposal)
    assert snap['status'] == 'snapshot_passed'
    assert snap['checks']['source_is_current_approved_file']
    assert snap['checks']['destination_is_current_approved_folder']
    assert snap['checks']['target_does_not_exist']
    assert snap['execution_authorized'] is False
    assert snap['trusted_execution_authority'] is False
    assert snap['proposal_fingerprint']
    assert snap['evidence_scope'] == 'current_local_workspace_read_only_snapshot'
    assert not (root / 'dest' / 'a.txt').exists()


def test_read_only_snapshot_blocks_existing_target_and_does_not_overwrite(tmp_path):
    root, workspace = workspace_with_file(tmp_path)
    proposal = copy_proposal(workspace)
    (root / 'dest' / 'a.txt').write_text('existing', encoding='utf-8')
    snap = inspect_workspace_proposal(workspace, proposal)
    assert snap['status'] == 'blocked'
    assert snap['reason_code'] == 'target_already_exists'
    assert snap['execution_authorized'] is False
    assert (root / 'dest' / 'a.txt').read_text() == 'existing'
    assert (root / 'a.txt').read_text() == 'original'


def test_read_only_snapshot_detects_missing_source_after_registry_snapshot(tmp_path):
    root, workspace = workspace_with_file(tmp_path)
    proposal = copy_proposal(workspace)
    (root / 'a.txt').unlink()
    snap = inspect_workspace_proposal(workspace, proposal)
    assert snap['status'] == 'blocked'
    assert snap['reason_code'].startswith('preflight_')
    assert snap['execution_authorized'] is False


def test_read_only_snapshot_blocks_stale_request_and_partial_command(tmp_path):
    _, workspace = workspace_with_file(tmp_path)
    proposal = copy_proposal(workspace)
    stale = {**proposal, 'workspace_version': 'forged'}
    assert inspect_workspace_proposal(workspace, stale)['reason_code'] == 'stale_workspace_version'
    partial = {**proposal, 'resolution_status': 'missing_fields', 'missing_fields': ['destination_id']}
    assert inspect_workspace_proposal(workspace, partial)['status'] == 'not_eligible'


def test_find_file_snapshot_does_not_claim_to_have_searched(tmp_path):
    _, workspace = workspace_with_file(tmp_path)
    p, _ = Resolver(workspace.registry).resolve_action(
        {'intent': 'FIND_FILE', 'slots': [{'role': 'QUERY', 'value': 'a.txt'}]},
        request_id='search')
    snap = inspect_workspace_proposal(workspace, p)
    assert snap['status'] == 'snapshot_passed'
    assert snap['checks']['bounded_to_approved_roots']
    assert snap['checks']['matches_not_enumerated_in_preflight']
    assert snap['execution_authorized'] is False


def test_no_action_never_has_live_snapshot_accept(tmp_path):
    _, workspace = workspace_with_file(tmp_path)
    p, _ = Resolver(workspace.registry).resolve_action(
        {'intent': 'NO_ACTION', 'slots': []}, request_id='stop')
    snap = inspect_workspace_proposal(workspace, p)
    assert snap['status'] == 'not_eligible'
    assert snap['execution_authorized'] is False


def test_q_task_null_is_explicitly_explained_without_faking_score():
    observed = {
        'asr_result': {'asr_producer': 'whisper-local:test'},
        'action_proposal': {'intent': 'COPY_FILE', 'resolution_status': 'complete'},
        'verifier_state': 'research_semantic_only_missing_os_evidence',
        'verifier_result': {
            'status': 'research_semantic_only_missing_os_evidence',
            'q_sem': .85, 'q_task': None, 'task_head_validated': False,
            'missing_mask': [True] * 12, 'feature_schema_version': '0.1',
            'calibration_id': 'synthetic:v3.1', 'model_id': 'a-test-model'},
    }
    diag = explain_verifier(observed, {'status': 'snapshot_passed',
                                        'reason_code': 'read_only_snapshot_passed_recheck_required'})
    assert diag['q_sem'] == .85
    assert diag['q_task'] is None
    assert diag['reason_code'] == 'task_unavailable_no_compatible_virtual_inventory'
    assert diag['missing_feature_count'] == 12
    assert 'source_exists' in diag['missing_feature_names']
    assert diag['calibration_id'] == 'synthetic:v3.1'
    assert diag['deployment_validated'] is False
    assert diag['research_score_authorizes_execution'] is False
    assert diag['read_only_os_snapshot_status'] == 'snapshot_passed'


def test_unscored_find_file_has_specific_reason_not_broken_verifier():
    d = explain_verifier({
        'verifier_state': 'not_eligible',
        'action_proposal': {'intent': 'FIND_FILE', 'resolution_status': 'complete'},
        'verifier_result': None})
    assert d['q_task'] is None
    assert d['reason_code'] == 'find_file_not_supported_by_v31_task_head'


def test_incomplete_proposal_has_specific_not_scored_reason():
    d = explain_verifier({
        'verifier_state': 'not_eligible',
        'action_proposal': {'intent': 'COPY_FILE', 'resolution_status': 'ambiguous'},
        'verifier_result': None})
    assert d['reason_code'] == 'unresolved_proposal_not_scored'
    assert d['deployment_validated'] is False


class Parser:
    def predict(self, text):
        return {'intent': 'COPY_FILE', 'slots': [
            {'role': 'SOURCE', 'value': 'a.txt'},
            {'role': 'DESTINATION', 'value': 'dest'}]}


class SyntheticPerfectVerifier:
    def __init__(self, registry):
        self.registry = registry

    def score(self, asr, parsed, proposal, evidence, *, resolver_config_id):
        return VerifierResult(proposal.request_id, proposal_fingerprint(proposal),
                              '0.1', {}, q_sem=1.0, q_task=1.0,
                              task_head_validated=False,
                              calibration_id='synthetic-only',
                              status='research_dual_calibrated')


class FakeModels:
    def __init__(self):
        self.loaded = {'qwen': Parser(), 'verifier': object()}
    def scorer(self, registry):
        return SyntheticPerfectVerifier(registry)


def test_perfect_synthetic_score_still_only_grants_exact_manual_preview(tmp_path):
    root, _ = workspace_with_file(tmp_path)
    c = {'roots': [str(root)], 'apps': build_registry([])}
    svc = DesktopService(FakeModels(), c)
    out = svc.prepare(text='copy a.txt to dest')
    assert out['review'] is not None
    assert out['verification']['q_sem'] == 1.0
    assert out['verification']['q_task'] == 1.0
    assert out['verification']['deployment_validated'] is False
    assert out['verification']['research_score_authorizes_execution'] is False
    assert out['read_only_os_snapshot']['status'] == 'snapshot_passed'
    assert out['trace']['execution']['status'] == 'awaiting_manual_confirmation'
    assert not (root / 'dest' / 'a.txt').exists()
    assert svc.execute(out['review']['token'], 'yes')['status'] == 'blocked'
    assert not (root / 'dest' / 'a.txt').exists()


def test_existing_target_blocks_before_executor_even_with_perfect_score(tmp_path):
    root, _ = workspace_with_file(tmp_path)
    (root / 'dest' / 'a.txt').write_text('already here')
    # The destination creates a second a.txt, so bare "a.txt" is correctly
    # ambiguous. Use the precise approved absolute path to isolate the
    # already-existing-target preflight rule instead of the resolver's ambiguity.
    source = str(root / 'a.txt')

    class ExactSourceParser:
        def predict(self, text):
            return {'intent': 'COPY_FILE', 'slots': [
                {'role': 'SOURCE', 'value': source},
                {'role': 'DESTINATION', 'value': 'dest'}]}

    models = FakeModels()
    models.loaded['qwen'] = ExactSourceParser()
    svc = DesktopService(models, {'roots': [str(root)], 'apps': build_registry([])})
    out = svc.prepare(text='copy ' + source + ' to dest')
    assert out['review'] is None
    assert out['read_only_os_snapshot']['status'] == 'blocked'
    assert out['read_only_os_snapshot']['reason_code'] == 'target_already_exists'
    assert out['trace']['execution']['status'] == 'blocked_read_only_preflight'
    assert svc.executor is None
    assert (root / 'dest' / 'a.txt').read_text() == 'already here'
