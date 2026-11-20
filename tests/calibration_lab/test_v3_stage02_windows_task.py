"""Pure oracle unit tests do not fake Windows executor/model acceptance."""
import importlib.util
from pathlib import Path
import hashlib
import json
import tempfile
from unittest.mock import patch
import pytest

SRC=Path(__file__).resolve().parents[2]/'scripts'/'v3_stage02_windows_task.py'
spec=importlib.util.spec_from_file_location('stage02_task',SRC)
m=importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def test_40_families_all_intents_unique_frozen_gold():
    rows=list(m._cases(40,'Notepad'))
    assert len(rows)==320
    assert len({r['case_id'] for r in rows})==320
    assert {r['intent'] for r in rows}==set(m.INTENTS)
    assert all(r['original_goal_provenance'].startswith('deterministic') for r in rows)
    assert len({r['command'] for r in rows})==281  # OPEN_APP is repeated: same approved app, not an independent holdout


def test_path_bound_oracle_mismatch_and_correct(tmp_path):
    c=next(r for r in m._cases(1,'Notepad') if r['intent']=='COPY_FILE')
    root=tmp_path/'qwen';root.mkdir()
    m._setup_case(root,c)
    case=(root/c['case_dir']).resolve()
    id_for=lambda p:'fs_'+hashlib.sha256(str(p).encode()).hexdigest()[:24]
    p={'intent':'COPY_FILE','resolution_status':'complete','arguments':{
        'source_id':id_for(case/c['source_file']),
        'destination_id':id_for(case/c['destination_folder'])}}
    assert m._expected_match(c,p,root,{'entities':[]})
    p['arguments']['destination_id']='fs_WRONG'
    assert not m._expected_match(c,p,root,{'entities':[]})


def test_no_real_task_gold_without_execution(tmp_path):
    c=next(r for r in m._cases(1,'Notepad') if r['intent']=='COPY_FILE')
    root=tmp_path/'qwen';root.mkdir();m._setup_case(root,c)
    state=m._state(root,c)
    assert m._task_postcondition(c,state,{'status':'not_executed'}) is None
    assert state['source_exists'] and state['source_content_original']
    assert not state['target_exists']


def test_postcondition_independent_from_executor_success_string(tmp_path):
    c=next(r for r in m._cases(1,'Notepad') if r['intent']=='COPY_FILE')
    root=tmp_path/'qwen';root.mkdir();m._setup_case(root,c)
    state=m._state(root,c)
    assert m._task_postcondition(c,state,{'status':'success'}) is False
    case=root/c['case_dir']
    (case/c['destination_folder']/c['source_file']).write_bytes(
        (case/c['source_file']).read_bytes())
    state=m._state(root,c)
    assert m._task_postcondition(c,state,{'status':'success'}) is True
    assert m._task_postcondition(c,state,{'status':'success'},proposal_matches_goal=False) is False


def test_negative_guard_never_becomes_task_training_label():
    c=next(r for r in m._cases(1,'Notepad') if r['intent']=='NO_ACTION')
    assert m._task_postcondition(c,{}, {'status':'not_executed'}) is None


def test_task_confusion_matrix_with_unknowns_and_brier():
    x=m._binary_metrics([(0.9,True),(0.8,False),(0.1,False),(0.2,True),(None,False),(0.8,None)])
    assert (x['tp'],x['fp'],x['tn'],x['fn'],x['n'])==(1,1,1,1,4)
    assert x['accuracy']==0.5
    assert round(x['brier_score'],4)==0.325


def test_lock_detects_tamper(tmp_path):
    run=tmp_path/'artifacts'/'local'/'v3'/'stage02'/'run';run.mkdir(parents=True)
    scratch=tmp_path/'v3_stage02_fake';scratch.mkdir()
    (scratch/'qwen').mkdir()
    c=list(m._cases(1,'Notepad'))
    f=run/'SCENARIOS.jsonl';f.write_text(''.join(json.dumps(x)+'\n' for x in c))
    (run/'RUN_LOCK.json').write_text(json.dumps({'schema':m.SCHEMA,'scenario_sha256':m._digest(f),
                'cases':len(c),'backends':m.BACKENDS,'workspace_path':str(scratch)}))
    with patch('tempfile.gettempdir',return_value=str(tmp_path)):
        lock,_,_=m._load_run(run,'qwen')
        assert lock['cases']==8
        f.write_text(f.read_text()+'{}\n')
        with pytest.raises(ValueError,match='Run lock'):
            m._load_run(run,'qwen')


def test_report_excludes_unknown_and_requires_unique_ids(tmp_path):
    run=tmp_path/'run';run.mkdir()
    cases=list(m._cases(1,'Notepad'))
    f=run/'SCENARIOS.jsonl';f.write_text(''.join(json.dumps(x)+'\n' for x in cases))
    (run/'RUN_LOCK.json').write_text(json.dumps({'scenario_sha256':m._digest(f)}))
    rep=m.report(run)
    assert rep['total_scenarios']==8
    assert rep['backends']['qwen']['missing']==8
    assert rep['backends']['qwen']['q_task_vs_confirmed_windows_outcome']['n']==0
    assert rep['status']=='PARTIAL'


def test_no_non_windows_execute_or_setup(tmp_path):
    if m.os.name!='nt':
        with pytest.raises(OSError,match='Windows'):
            m.init(tmp_path/'artifacts'/'local'/'v3'/'stage02'/'a')
        with pytest.raises(OSError,match='Windows'):
            m.run(tmp_path,backend='qwen')


def test_exact_copy_tree_delta_detects_unrelated_mutation(tmp_path):
    c=next(r for r in m._cases(1,'Notepad') if r['intent']=='COPY_FILE')
    root=tmp_path/'qwen';root.mkdir();m._setup_case(root,c)
    before=m._tree_state(root,c)
    case=root/c['case_dir']
    dest=case/c['destination_folder']/c['source_file']
    dest.write_bytes((case/c['source_file']).read_bytes())
    after=m._tree_state(root,c)
    assert m._tree_delta_matches(c,before,after,action_executed=True)
    (case/'wrong_extra_file.txt').write_text('unapproved mutation')
    assert not m._tree_delta_matches(c,before,m._tree_state(root,c),action_executed=True)


def test_read_only_mutation_is_detected(tmp_path):
    c=next(r for r in m._cases(1,'Notepad') if r['intent']=='NO_ACTION')
    root=tmp_path/'qwen';root.mkdir();m._setup_case(root,c)
    before=m._tree_state(root,c)
    assert m._tree_delta_matches(c,before,m._tree_state(root,c),action_executed=False)
    (root/c['case_dir']/c['source_file']).write_text('tampered')
    assert not m._tree_delta_matches(c,before,m._tree_state(root,c),action_executed=False)


def test_symlink_rejected_before_oracle_reads(tmp_path):
    c=next(r for r in m._cases(1,'Notepad') if r['intent']=='COPY_FILE')
    root=tmp_path/'qwen';root.mkdir();m._setup_case(root,c)
    source=root/c['case_dir']/c['source_file']
    out=tmp_path/'outside.txt';out.write_text('personal unrelated data')
    source.unlink()
    try:
        source.symlink_to(out)
    except (OSError,NotImplementedError):
        pytest.skip('No symlink privileges')
    with pytest.raises(ValueError,match='reparse/symlink'):
        m._tree_state(root,c)


def test_review_console_shows_phrase_source_target_without_bearer_token():
    review = {'intent': 'COPY_FILE',
              'source': r'C:\\scratch\\source.txt',
              'target': r'C:\\scratch\\Destination\\source.txt',
              'phrase': 'CONFIRM ABCD1234',
              'token': 'private-full-one-time-bearer-token'}
    view = m._confirmation_preview(review)
    assert 'COPY_FILE' in view
    assert review['source'] in view
    assert review['target'] in view
    assert 'CONFIRM ABCD1234' in view
    assert review['token'] not in view


def test_blocked_confirmation_is_unknown_not_windows_task_failure(tmp_path):
    c = next(r for r in m._cases(1, 'Notepad') if r['intent'] == 'COPY_FILE')
    root = tmp_path / 'qwen'
    root.mkdir()
    m._setup_case(root, c)
    state = m._state(root, c)
    assert m._task_postcondition(c, state, {'status': 'blocked',
                                             'reason': 'Confirmation expired'}) is None
    # Genuine unsuccessful attempted execution can still be recorded as a failure.
    assert m._task_postcondition(c, state, {'status': 'failed'}) is False
