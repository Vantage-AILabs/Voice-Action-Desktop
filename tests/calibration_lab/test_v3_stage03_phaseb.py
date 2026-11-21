"""No GPU needed: Phase B integrity, leakage and decision-control unit tests."""
from pathlib import Path
import importlib.util
import json
import pytest

ROOT=Path(__file__).resolve().parents[2] / 'scripts'

def load(name):
    spec=importlib.util.spec_from_file_location(name,ROOT/(name+'.py'))
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

c=load('v3_stage03_human_collect')
a=load('v3_stage03_offline_calibration')


def row(*, cid, family, backend='qwen', intent='COPY_FILE', q=.9, y=True):
    return {'schema':c.SCHEMA,'case_id':cid,'family_id':family,
            'original_goal_provenance':'human_written','original_goal_human_reviewed':True,
            'domain':'real_user_text','intent':intent,'backend':backend,
            'q_sem':q,'y_sem':y,'q_task':None,'y_task':None,
            'windows_postcondition_verified':False,
            'verifier_model_id':'sha256:'+c.R2_SHA,
            'goal_sha256':f'goal-{cid}','execution_status':'not_executed'}


def write(folder,split,rows):
    folder.mkdir(parents=True,exist_ok=True)
    (folder/(split+'.jsonl')).write_text(''.join(json.dumps(r)+'\n' for r in rows),encoding='utf-8')


def test_family_assignment_stable_across_backends():
    assert c.family_split('family-011')==c.family_split('family-011')
    assert c.family_split('family-011') in c.SPLITS
    with pytest.raises(ValueError):c.family_split('x')


def test_record_preserves_unknown_task_and_persists_human_label(tmp_path):
    out=tmp_path/'artifacts/local/v3/stage03/human'
    obs={'action_proposal':{'intent':'COPY_FILE'},'verifier_result':{'q_sem':0.81,'q_task':0.72,
         'status':'ok','calibration_id':'test'}}
    result=c.record_evidence(out=out,family='family-a',text='Copy notes.txt to Inbox',
                             expected_intent='COPY_FILE',backend='qwen',observed=obs,
                             human_label=False,human_attested=True,model_id='sha256:'+c.R2_SHA)
    assert result['y_task'] is None
    rows=a.read_jsonl(out/(c.family_split('family-a')+'.jsonl'))
    assert rows[0]['q_task']==.72 and rows[0]['windows_postcondition_verified'] is False
    assert rows[0]['y_sem'] is False and rows[0]['execution_status']=='not_executed'
    with pytest.raises(ValueError,match='already recorded'):
        c.record_evidence(out=out,family='family-a',text='Copy notes.txt to Inbox',
                          expected_intent='COPY_FILE',backend='qwen',observed=obs,
                          human_label=False,human_attested=True,model_id='sha256:'+c.R2_SHA)
    with pytest.raises(ValueError,match='Identical goal'):
        c.record_evidence(out=out,family='family-b',text='Copy notes.txt to Inbox',
                          expected_intent='COPY_FILE',backend='t36',observed=obs,
                          human_label=False,human_attested=True,model_id='sha256:'+c.R2_SHA)


def test_wrong_intent_cannot_be_labeled_success(tmp_path):
    out=tmp_path/'artifacts/local/v3/stage03/human'
    obs={'action_proposal':{'intent':'COPY_FILE'},'verifier_result':{'q_sem':.95,'q_task':.7}}
    with pytest.raises(ValueError,match='mismatched predicted intent'):
        c.record_evidence(out=out,family='family-a',text='Open notepad',expected_intent='OPEN_APP',
                          backend='qwen',observed=obs,human_label=True,human_attested=True,
                          model_id='sha256:'+c.R2_SHA)


def test_no_unverified_neural_guard_scores(tmp_path):
    out=tmp_path/'artifacts/local/v3/stage03/human'
    observed={'action_proposal':{'intent':'FIND_FILE'},'verifier_result':{'q_sem':0.99,'q_task':0.99}}
    result=c.record_evidence(out=out,family='family-a',text='Find notes.txt',
                             expected_intent='FIND_FILE',backend='qwen',observed=observed,
                             human_label=True,human_attested=True,model_id='sha256:'+c.R2_SHA)
    assert result['q_sem'] is None and result['q_task'] is None


def test_refuse_scratch_outside_temp(tmp_path):
    with pytest.raises(ValueError,match='existing'):
        c.validate_scratch(tmp_path/'other-name')


def test_reject_leaked_human_family(tmp_path):
    d=tmp_path/'data'
    write(d,'temperature_calibration',[row(cid='a',family='same')])
    write(d,'policy_tuning',[row(cid='b',family='same')])
    with pytest.raises(ValueError,match='Family leakage'):
        a.validate_records(d)


def test_reject_synthetic_label_and_fake_task(tmp_path):
    d=tmp_path/'data'
    first=row(cid='a',family='f1')
    first['original_goal_provenance']='deterministic_programmatic_not_human'
    write(d,'temperature_calibration',[first])
    with pytest.raises(ValueError,match='synthetic'):
        a.validate_records(d)
    first['original_goal_provenance']='human_written'
    first['q_task']=0.82;first['y_task']=True
    write(d,'temperature_calibration',[first])
    with pytest.raises(ValueError,match='Task gold'):
        a.validate_records(d)


def test_no_unauthorized_checkpoint(tmp_path):
    d=tmp_path/'data'
    first=row(cid='a',family='f1');first['verifier_model_id']='sha256:other'
    write(d,'temperature_calibration',[first])
    with pytest.raises(ValueError,match='R2 model'):
        a.validate_records(d)


def test_temperature_fit_is_finite_and_helps_calibration():
    v=[(0.93,True,f'f{i}') for i in range(25)]+[(0.86,False,f'g{i}') for i in range(25)]
    out=a.fit_temperature(v)
    assert 0.1<=out['temperature']<=10
    assert out['nll_after']<=out['nll_before']+1e-12
    assert 0<=a.recalibrated(.8,out['temperature'])<=1


def test_policy_refuses_all_positive_samples():
    values=[(.99,True,f'f{i}') for i in range(40)]
    assert not a.adequacy(values,purpose='policy')['ready']
    # A threshold might appear perfect; adequacy must block upstream.


def test_fit_is_research_only_without_task_labels_and_never_uses_final(tmp_path):
    d=tmp_path/'human'
    make=lambda split,backend:[row(cid=f'{split}-{backend}-{i}',family=f'{split}-{backend}-f{i}',
                                   backend=backend,q=.8 if i%2 else .2,y=bool(i%2))
                               for i in range(42)]
    for name in ('temperature_calibration','policy_tuning','final_test'):
        write(d,name,make(name,'qwen')+make(name,'t36'))
    out=tmp_path/'artifacts/local/v3/stage03/fit1'
    result=a.fit(d,out)
    assert result['status']=='COLLECT_MORE_INDEPENDENT_EVIDENCE'
    assert result['backends']['qwen']['sem']['eligible_for_exploratory_fit']
    assert not result['backends']['qwen']['task']['eligible_for_exploratory_fit']
    assert result['task_head_validated'] is False and result['production_deployment_authorized'] is False
    assert 'final_test' not in result['source_sha256']
    finalout=tmp_path/'artifacts/local/v3/stage03/final1'
    tested=a.final_test(d,out/'STAGE03_CALIBRATION_CANDIDATE.json',finalout)
    assert tested['status']=='FINAL_TEST_NOT_FULLY_EVALUABLE'
    assert tested['backends']['qwen']['task']['evaluation'] is None


def test_fit_detects_changed_calibration_data_at_final(tmp_path):
    d=tmp_path/'human'
    write(d,'temperature_calibration',[row(cid='a',family='fam-a')])
    write(d,'policy_tuning',[row(cid='b',family='fam-b')])
    write(d,'final_test',[row(cid='c',family='fam-c')])
    out=tmp_path/'artifacts/local/v3/stage03/fit1'
    a.fit(d,out)
    with (d/'temperature_calibration.jsonl').open('a') as stream:
        stream.write(json.dumps(row(cid='d',family='fam-d'))+'\n')
    with pytest.raises(ValueError,match='changed'):
        a.final_test(d,out/'STAGE03_CALIBRATION_CANDIDATE.json',
                     tmp_path/'artifacts/local/v3/stage03/final1')
