"""V2 NLU routing contracts; fully mocked, no model downloads or OS actions."""
import pytest

from src.nlu.unified_runtime import MODES, UnifiedNLURuntime
from src.resolver.er_runtime import Registry, Resolver


class Parser:
    def __init__(self, intent='OPEN_APP', *, failure=None):
        self.intent = intent
        self.failure = failure
        self.calls = 0

    def predict(self, text):
        self.calls += 1
        if self.failure:
            raise self.failure
        if self.intent in {'NO_ACTION', 'OOS'}:
            return {'intent': self.intent, 'slots': []}
        return {'intent': 'OPEN_APP', 'slots': [{'role': 'APP', 'value': 'Chrome'}]}


@pytest.fixture
def registry():
    return Registry([{'entity_id': 'app_chrome', 'entity_type': 'app',
                      'name': 'Chrome', 'aliases': [], 'active': True}],
                    'v2-model-mode-test')


def runtime(registry, mode, *, qwen=None, distilbert=None):
    return UnifiedNLURuntime(Resolver(registry), qwen=qwen, distilbert=distilbert,
                             mode=mode)


def test_routing_modes_are_explicit_and_stable():
    assert MODES == ('primary_fallback', 'qwen_only', 'distilbert_only',
                     'compare_no_execute')


def test_distilbert_only_does_not_call_qwen(registry):
    q = Parser('OOS')
    d = Parser()
    r = runtime(registry, 'distilbert_only', qwen=q, distilbert=d).run(
        'Open Chrome', request_id='t36')
    assert r['backend'] == 'distilbert_t36'
    assert r['nlu']['intent'] == 'OPEN_APP'
    assert r['fallback_used'] is False
    assert q.calls == 0 and d.calls == 1
    assert len(r['backend_attempts']) == 1
    assert r['backend_attempts'][0]['status'] == 'ok'
    assert r['backend_attempts'][0]['latency_ms'] >= 0
    assert r['execution_authorized'] is False


def test_qwen_only_does_not_call_distilbert(registry):
    q, d = Parser(), Parser('OOS')
    r = runtime(registry, 'qwen_only', qwen=q, distilbert=d).run(
        'Open Chrome', request_id='qwen')
    assert r['backend'] == 'qwen_4b_qlora'
    assert r['nlu']['intent'] == 'OPEN_APP'
    assert q.calls == 1 and d.calls == 0


def test_forced_mode_does_not_fallback_if_unavailable(registry):
    d = Parser()
    r = runtime(registry, 'qwen_only', distilbert=d).run(
        'Open Chrome', request_id='unavailable')
    assert r['backend'] is None
    assert r['next_step'] == 'nlu_unavailable'
    assert r['backend_attempts'][0]['status'] == 'not_loaded'
    assert d.calls == 0


def test_primary_fallback_keeps_legacy_behavior(registry):
    q = Parser(failure=RuntimeError('secret local model path'))
    d = Parser()
    r = runtime(registry, 'primary_fallback', qwen=q, distilbert=d).run(
        'Open Chrome', request_id='fallback')
    assert r['backend'] == 'distilbert_t36'
    assert r['fallback_used'] is True
    assert [a['status'] for a in r['backend_attempts']] == ['error', 'ok']
    assert r['previous_backend_errors'] == [{'backend': 'qwen_4b_qlora',
                                              'error_type': 'RuntimeError'}]
    assert 'secret' not in str(r)


def test_compare_both_models_cannot_choose_or_authorize(registry):
    q, d = Parser(), Parser('OOS')
    r = runtime(registry, 'compare_no_execute', qwen=q, distilbert=d).run(
        'Open Chrome', request_id='compare')
    assert q.calls == d.calls == 1
    assert r['backend'] is None
    assert r['nlu'] is None
    assert r['action_proposal'] is None
    assert r['resolver_evidence'] is None
    assert r['next_step'] == 'comparison_only_no_execution'
    assert r['execution_authorized'] is False
    assert [x['nlu']['intent'] for x in r['comparison']] == ['OPEN_APP', 'OOS']
    assert [x['backend'] for x in r['comparison']] == [
        'qwen_4b_qlora', 'distilbert_t36']
    assert len(r['backend_attempts']) == 2


def test_compare_one_failure_still_records_second_without_leaking_path(registry):
    q = Parser(failure=OSError('C:/Private/files/secret.txt'))
    d = Parser()
    r = runtime(registry, 'compare_no_execute', qwen=q, distilbert=d).run(
        'Open Chrome', request_id='compare-one')
    assert [x['backend'] for x in r['comparison']] == ['distilbert_t36']
    assert [a['status'] for a in r['backend_attempts']] == ['error', 'ok']
    assert 'C:/Private' not in str(r)
    assert r['execution_authorized'] is False


def test_invalid_mode_rejected_before_inference(registry):
    with pytest.raises(ValueError, match='Unknown NLU mode'):
        runtime(registry, 'auto_accept', qwen=Parser())
