from dataclasses import asdict
from pathlib import Path
from src.desktop_app.service import DesktopService
from src.integration.windows_apps import build_registry
from src.policy.rules import proposal_fingerprint
from src.shared.contracts import VerifierResult


class Parser:
    def __init__(self,intent='COPY_FILE'):
        self.intent=intent
    def predict(self,text):
        return {'intent':self.intent,'slots':[] if self.intent in {'NO_ACTION','OOS'} else [
            {'role':'SOURCE','value':'a.txt'}, {'role':'DESTINATION','value':'dest'}]}


class SyntheticHighScorer:
    def __init__(self,registry): self.registry=registry
    def score(self,asr,parse,proposal,evidence,*,resolver_config_id):
        return VerifierResult(proposal.request_id,proposal_fingerprint(proposal),'0.1',{},
            q_sem=1.0,q_task=1.0,task_head_validated=False,calibration_id='synthetic',
            status='research_dual_calibrated')


class Models:
    def __init__(self,intent='COPY_FILE'):
        self.loaded={'qwen':Parser(intent),'verifier':object()}
    def scorer(self,registry): return SyntheticHighScorer(registry)


def config(tmp_path):
    root=tmp_path/'workspace'
    root.mkdir()
    (root/'a.txt').write_text('original')
    (root/'dest').mkdir()
    return root,{'roots':[str(root)],'apps':build_registry([])}


def test_synthetic_perfect_scores_only_prepare_review(tmp_path):
    root,c=config(tmp_path)
    service=DesktopService(Models(),c)
    result=service.prepare(text='copy a.txt to dest')
    assert result['review'] is not None
    assert result['observation']['execution_authorized'] is False
    assert result['observation']['research_v33']['execution_authorized'] is False
    assert not (root/'dest'/'a.txt').exists()
    assert service.execute(result['review']['token'],'yes')['status']=='blocked'
    assert not (root/'dest'/'a.txt').exists()


def test_new_command_invalidates_old_review_even_if_cancelled(tmp_path):
    root,c=config(tmp_path)
    models=Models()
    service=DesktopService(models,c)
    previous=service.prepare(text='copy a.txt to dest')['review']
    models.loaded['qwen']=Parser('NO_ACTION')
    assert service.prepare(text='do nothing')['review'] is None
    assert service.execute(previous['token'],previous['phrase'])['status']=='blocked'
    assert not (root/'dest'/'a.txt').exists()


def test_verifier_missing_fails_closed(tmp_path):
    import pytest
    from src.desktop_app.workspace import SafetyError
    _,c=config(tmp_path)
    models=Models()
    del models.loaded['verifier']
    with pytest.raises(SafetyError): DesktopService(models,c).prepare(text='copy a.txt to dest')


def test_v2_compare_mode_is_in_memory_and_cannot_prepare_or_execute(tmp_path):
    root, c = config(tmp_path)
    c['nlu_mode'] = 'compare_no_execute'
    models = Models()
    models.loaded['distilbert'] = Parser('COPY_FILE')
    # A side-by-side diagnostic should not require Verifier model weights.
    del models.loaded['verifier']
    service = DesktopService(models, c)
    out = service.prepare(text='copy a.txt to dest')
    assert out['review'] is None
    assert service.executor is None
    assert out['observation']['execution_authorized'] is False
    assert out['observation']['nlu_result']['next_step'] == 'comparison_only_no_execution'
    assert out['observation']['pipeline_status'] == 'observed_comparison_no_execution'
    assert len(out['observation']['nlu_result']['comparison']) == 2
    assert out['trace']['storage'] == 'session_memory_only'
    assert out['trace']['nlu']['mode'] == 'compare_no_execute'
    assert out['trace']['nlu']['selected_backend'] is None
    assert service.execute('forged', 'CONFIRM forged')['status'] == 'blocked'
    assert not (root/'dest'/'a.txt').exists()


def test_v2_service_honors_distilbert_only_and_shows_trace(tmp_path):
    root, c = config(tmp_path)
    c['nlu_mode'] = 'distilbert_only'
    models = Models()
    models.loaded['distilbert'] = Parser('NO_ACTION')
    service = DesktopService(models, c)
    out = service.prepare(text='do nothing')
    assert out['review'] is None
    assert out['trace']['nlu']['selected_backend'] == 'distilbert_t36'
    assert out['trace']['nlu']['mode'] == 'distilbert_only'
    assert out['trace']['nlu']['attempts'][0]['status'] == 'ok'
    assert out['trace']['policy']['execution_authorized'] is False
    assert not (root/'dest'/'a.txt').exists()
