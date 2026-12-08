import pytest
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


def test_v3_service_defaults_to_qwen_only(tmp_path):
    root, conf = config(tmp_path)
    models = Models('NO_ACTION')
    models.loaded['distilbert'] = Parser('COPY_FILE')
    out = DesktopService(models, conf).prepare(text='do nothing')
    assert out['trace']['nlu']['mode'] == 'qwen_only'
    assert out['trace']['nlu']['selected_backend'] == 'qwen_4b_qlora'
    assert len(out['trace']['nlu']['attempts']) == 1
    assert out['trace']['nlu']['attempts'][0]['backend'] == 'qwen_4b_qlora'
    assert out['review'] is None
    assert not (root/'dest'/'a.txt').exists()


def test_v3_qwen_unavailable_never_invokes_loaded_distilbert(tmp_path):
    root, conf = config(tmp_path)
    models = Models('NO_ACTION')
    del models.loaded['qwen']
    models.loaded['distilbert'] = Parser('COPY_FILE')
    out = DesktopService(models, conf).prepare(text='copy a.txt to dest')
    assert out['trace']['nlu']['mode'] == 'qwen_only'
    assert out['trace']['nlu']['selected_backend'] is None
    assert out['observation']['pipeline_status'] == 'nlu_unavailable'
    assert out['review'] is None
    assert len(out['trace']['nlu']['attempts']) == 1
    assert out['trace']['nlu']['attempts'][0]['status'] == 'not_loaded'
    assert not (root/'dest'/'a.txt').exists()


def test_v3_saved_legacy_fallback_is_migrated_without_auto_switch(tmp_path):
    root, conf = config(tmp_path)
    conf['nlu_mode'] = 'primary_fallback'  # legacy V2 preference
    models = Models('NO_ACTION')
    del models.loaded['qwen']
    models.loaded['distilbert'] = Parser('COPY_FILE')
    out = DesktopService(models, conf).prepare(text='copy a.txt to dest')
    assert out['trace']['nlu']['mode'] == 'qwen_only'
    assert out['trace']['nlu']['selected_backend'] is None
    assert out['review'] is None
    assert not (root/'dest'/'a.txt').exists()


def test_v3_explicit_distilbert_is_selected_over_qwen(tmp_path):
    root, conf = config(tmp_path)
    conf['nlu_mode'] = 'distilbert_only'
    models = Models('COPY_FILE')
    models.loaded['distilbert'] = Parser('NO_ACTION')
    out = DesktopService(models, conf).prepare(text='do nothing')
    assert out['trace']['nlu']['mode'] == 'distilbert_only'
    assert out['trace']['nlu']['selected_backend'] == 'distilbert_t36'
    assert len(out['trace']['nlu']['attempts']) == 1
    assert out['trace']['nlu']['attempts'][0]['backend'] == 'distilbert_t36'
    assert out['review'] is None
    assert not (root/'dest'/'a.txt').exists()


def test_copy_phrase_is_normalized_before_model_and_shows_original(tmp_path):
    class CopyParser:
        def predict(self, text):
            assert text == 'copy notes.txt to Reports'
            return {'intent': 'COPY_FILE', 'slots': {
                'SOURCE': 'notes.txt', 'DESTINATION': 'Reports'}}

    root, conf = config(tmp_path)
    (root / 'notes.txt').write_text('notes')
    (root / 'Reports').mkdir()
    models = Models()
    models.loaded['qwen'] = CopyParser()
    service = DesktopService(models, conf)
    response = service.prepare(text='Make a copy of notes.txt in Reports')

    assert response['trace']['desktop_input']['original_text'] == 'Make a copy of notes.txt in Reports'
    assert response['review']['target'] == str(root / 'Reports' / 'notes.txt')
    assert not (root / 'Reports' / 'notes.txt').exists()


def test_existing_destination_requires_new_review_and_keeps_existing_file(tmp_path):
    root, conf = config(tmp_path)
    original_target = root / 'dest' / 'a.txt'
    original_target.write_text('existing')
    import os
    from src.desktop_app.executor import ConfirmedExecutor
    from test_safety import PortableTestFiles
    service = DesktopService(Models(), conf, executor_factory=lambda workspace: ConfirmedExecutor(
        workspace, files=None if os.name == 'nt' else PortableTestFiles()))

    response = service.prepare(text='copy a.txt to dest')
    source = next(row for row in response['candidates'] if row['detail'] == str(root / 'a.txt'))
    response = service.answer_clarification(selected_entity_id=source['entity_id'])
    assert response['status'] == 'destination_conflict'
    assert response['conflict'] == {'source': str(root / 'a.txt'), 'target': str(original_target)}
    assert response['review'] is None
    assert service.resolve_conflict('a.txt')['status'] == 'destination_conflict'
    response = service.resolve_conflict('a copy.txt')

    review = response['review']
    assert review['target'] == str(root / 'dest' / 'a copy.txt')
    assert response['verification']['reason_code'] == 'destination_name_changed_score_unavailable'
    conf['automatic_search'] = True
    assert service.execute(review['token'], None, automatic_search=True)['status'] == 'blocked'
    assert not (root / 'dest' / 'a copy.txt').exists()

    service.prepare(text='copy a.txt to dest')
    assert service.answer_clarification(selected_entity_id=source['entity_id'])['status'] == 'destination_conflict'
    review = service.resolve_conflict('a copy.txt')['review']
    result = service.execute(review['token'], review['phrase'])
    assert result['status'] == 'success', result
    assert (root / 'dest' / 'a copy.txt').read_text() == 'original'
    assert original_target.read_text() == 'existing'


def test_spoken_file_search_ranks_and_lists_distinct_approved_paths(tmp_path):
    class SearchParser:
        def predict(self, text):
            return {'intent': 'FIND_FILE', 'slots': {'QUERY': text.removeprefix('find ')}}

    root, conf = config(tmp_path)
    exact = [root / 'report.txt', root / 'dest' / 'report.txt']
    fuzzy = root / 'reprot.txt'
    for path in [*exact, fuzzy, tmp_path / 'report.txt']:
        path.write_text('test')
    models = Models()
    models.loaded['qwen'] = SearchParser()
    service = DesktopService(models, conf)
    review = service.prepare(text='find report dot txt')['review']
    assert service.execute(review['token'], None, automatic_search=True)['status'] == 'blocked'
    result = service.execute(review['token'], review['phrase'])
    assert set(result['matches']) == set(map(str, exact))
    assert result['suggestions'] == [{'path': str(fuzzy), 'name': fuzzy.name, 'match': 'fuzzy'}]

    conf['automatic_search'] = True
    extra = root / 'report old.txt'
    extra.write_text('partial')
    review = service.prepare(text='find report')['review']
    result = service.execute(review['token'], None, automatic_search=True)
    assert set(result['matches'][:2]) == set(map(str, exact))
    assert result['matches'][2] == str(extra)


def test_automatic_app_setting_cannot_bypass_confirmation_for_file_changes(tmp_path):
    root, conf = config(tmp_path)
    conf["automatic_open"] = True
    service = DesktopService(Models(), conf)
    review = service.prepare(text="copy a.txt to dest")["review"]
    assert service.execute(review["token"], "", automatic_open=True)["status"] == "blocked"
    assert not (root / "dest" / "a.txt").exists()


def test_automatic_open_is_opt_in_and_rechecks_installed_app(tmp_path, monkeypatch):
    from src.desktop_app.executor import ConfirmedExecutor

    class OpenParser:
        def predict(self, text):
            return {"intent": "OPEN_APP", "slots": [{"role": "APP", "value": "Calculator"}]}

    _, conf = config(tmp_path)
    installed = [{"Name": "Calculator", "AppID": "Microsoft.WindowsCalculator_8wekyb3d8bbwe!App"}]
    conf["apps"] = build_registry(installed, approve_ids=[installed[0]["AppID"]])
    checks, launches = [], []

    def inventory():
        checks.append(True)
        return installed

    def launch(plan, confirmation):
        assert confirmation == plan["confirmation_phrase"]
        launches.append(plan["windows_app_id"])
        return {"status": "success"}

    monkeypatch.setattr("src.desktop_app.executor.launch_confirmed_manual_app", launch)
    models = Models()
    models.loaded["qwen"] = OpenParser()
    service = DesktopService(models, conf, executor_factory=lambda w: ConfirmedExecutor(w, inventory=inventory))
    review = service.prepare(text="Open Calculator")["review"]
    assert service.execute(review["token"], "", automatic_open=True)["status"] == "blocked"
    assert not launches
    conf["automatic_open"] = True
    assert service.execute(review["token"], "", automatic_open=True)["status"] == "success"
    assert launches == [installed[0]["AppID"]]
    assert len(checks) == 2



def _enabled_search(tmp_path):
    class SearchParser:
        def predict(self, _):
            return {"intent": "FIND_FILE", "slots": {"QUERY": "a.txt"}}

    root, conf = config(tmp_path)
    conf["automatic_search"] = True
    models = Models()
    models.loaded["qwen"] = SearchParser()
    return root, DesktopService(models, conf)


def test_policy_rejection_prevents_preview(tmp_path, monkeypatch):
    from src.desktop_app import service as module
    _, service = _enabled_search(tmp_path)
    original = module.observe

    def rejected(*args, **kwargs):
        result = original(*args, **kwargs)
        result["decision"]["reason_code"] = "negative_intent"
        return result

    monkeypatch.setattr(module, "observe", rejected)
    assert service.prepare(text="find a.txt")["review"] is None
    assert service.executor is None


def test_missing_resolver_evidence_requires_manual_search_review(tmp_path, monkeypatch):
    from src.desktop_app import service as module
    _, service = _enabled_search(tmp_path)
    original = module.observe

    def missing(*args, **kwargs):
        result = original(*args, **kwargs)
        result["resolver_evidence"] = None
        return result

    monkeypatch.setattr(module, "observe", missing)
    review = service.prepare(text="find a.txt")["review"]
    assert service.execute(review["token"], None, automatic_search=True)["status"] == "blocked"
    assert service.execute(review["token"], review["phrase"])["status"] == "success"


def test_changed_workspace_and_consumed_token_cannot_search(tmp_path):
    root, service = _enabled_search(tmp_path)
    response = service.prepare(text="find a.txt")
    review = response["review"]
    assert response["automatic_intent"] == "FIND_FILE"
    (root / "a.txt").rename(root / "other.txt")
    assert service.execute(review["token"], None, automatic_search=True)["status"] == "blocked"
    assert service.execute(review["token"], review["phrase"])["status"] == "blocked"


@pytest.mark.parametrize('case', ['missing', 'unknown', 'malformed', 'unsupported', 'rejected', 'stale',
                                   'stale_fingerprint', 'forged_retrieval', 'malformed_span', 'score_only'])
def test_invalid_research_evidence_never_grants_automatic_search(case, tmp_path, monkeypatch):
    from src.desktop_app import service as module
    _, service = _enabled_search(tmp_path)
    original = module.observe

    def altered(*args, **kwargs):
        result = original(*args, **kwargs)
        research = result['research_v33']
        if case == 'missing':
            result.pop('research_v33')
        elif case == 'malformed':
            result['research_v33'] = [research]
        elif case == 'stale':
            research['resolver_proof']['workspace_version'] = 'previous'
        elif case == 'stale_fingerprint':
            research['resolver_proof']['proposal_fingerprint'] = '0' * 64
        elif case == 'forged_retrieval':
            result['resolver_evidence']['retrieval'] = [{'entity_id': 'unknown'}]
        elif case == 'malformed_span':
            result['parse_result']['slot_spans'] = [False]
        elif case == 'score_only':
            research.update(route='review_high_scoring', q_sem=1., q_task=1.)
        else:
            research['route'] = case
        return result

    monkeypatch.setattr(module, 'observe', altered)
    output = service.prepare(text='find a.txt')
    assert 'automatic_intent' not in output
    review = output['review']
    assert service.execute(review['token'], None, automatic_search=True)['status'] == 'blocked'
    assert service.execute(review['token'], review['phrase'])['status'] == 'success'
