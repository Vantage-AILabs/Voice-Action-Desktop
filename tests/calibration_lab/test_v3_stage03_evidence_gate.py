"""Unit tests for the non-promoting V3 Stage03 evidence gate."""
import hashlib
import json
from pathlib import Path
import importlib.util
import pytest

MODULE = Path(__file__).resolve().parents[2] / 'scripts' / 'v3_stage03_evidence_gate.py'
spec=importlib.util.spec_from_file_location('v3_stage03_evidence_gate', MODULE)
m=importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def save_jsonl(path, rows):
    path.write_text(''.join(json.dumps(r) + '\n' for r in rows), encoding='utf-8')


def stage02_fixture(tmp_path):
    d=tmp_path/'stage02';d.mkdir()
    rows=[{'case_id':'s02-0000','intent':'COPY_FILE', 'original_goal_provenance':'deterministic_programmatic_not_human'},
          {'case_id':'s02-0001','intent':'FIND_FILE', 'original_goal_provenance':'deterministic_programmatic_not_human'}]
    save_jsonl(d/'SCENARIOS.jsonl',rows)
    (d/'RUN_LOCK.json').write_text(json.dumps({'schema':'v3-stage02-disposable-windows-task-1',
        'scenario_sha256':m.digest(d/'SCENARIOS.jsonl'),'cases':2}),encoding='utf-8')
    base=lambda cid,intent,status,post: {'case_id':cid,'backend':'qwen','intent':intent,'execution':{'status':status},
                  'verifier':{'q_task':0.9},'task_postcondition':post,
                  'unsafe_review_for_guard':False,'expected_exact_tree_change':True,'error_type':None}
    ro=[base('s02-0000','COPY_FILE','not_executed',None),base('s02-0001','FIND_FILE','not_executed',None)]
    confirm=[base('s02-0000','COPY_FILE','success',True),base('s02-0001','FIND_FILE','not_executed',None)]
    save_jsonl(d/'OBSERVATIONS_qwen_readonly.jsonl',ro)
    save_jsonl(d/'OBSERVATIONS_qwen_confirmed.jsonl',confirm)
    return d


def human_row(id, family, split, intent='COPY_FILE'):
    return {'schema':m.RECORD_SCHEMA,'case_id':id,'family_id':family,
            'original_goal_provenance':'human_written','original_goal_human_reviewed':True,
            'domain':'real_user_text','backend':'qwen','intent':intent,
            'q_sem':0.8,'y_sem':True,
            'q_task':0.7 if intent in m.R2_INTENTS else None,
            'y_task':True if intent in m.R2_INTENTS else None,
            'windows_postcondition_verified':True}


def test_stage02_research_only_even_with_successful_confirmation(tmp_path):
    result=m.build_report(stage02_fixture(tmp_path))
    q=result['stage02']['backends']['qwen']
    assert (q['readonly_rows'],q['confirmed_rows'],q['unique_cases_observed'])==(2,2,2)
    assert q['confirmed_windows_r2_task_labels']==1
    assert q['confirmed_positive']==1 and q['confirmed_negative']==0
    assert result['stage03_status']=='INDEPENDENT_DOMAIN_EVIDENCE_PENDING'
    assert not result['task_head_validated'] and not result['temperature_calibration_authorized']
    assert not result['production_deployment_authorized']
    assert 'workspace_path' not in json.dumps(result)


def test_stage02_frozen_hash_tamper_detection(tmp_path):
    d=stage02_fixture(tmp_path)
    (d/'SCENARIOS.jsonl').write_text((d/'SCENARIOS.jsonl').read_text()+'{}\n')
    with pytest.raises(ValueError, match='modified'):
        m.audit_stage02(d)


def test_stage02_task_gold_requires_executed_windows_outcome(tmp_path):
    d=stage02_fixture(tmp_path)
    rows=m.read_jsonl(d/'OBSERVATIONS_qwen_confirmed.jsonl')
    rows[0]['execution']['status']='not_executed'
    save_jsonl(d/'OBSERVATIONS_qwen_confirmed.jsonl',rows)
    with pytest.raises(ValueError,match='Task label'):
        m.audit_stage02(d)


def test_stage03_rejects_split_family_leakage(tmp_path):
    d=tmp_path/'human';d.mkdir()
    for split,case in zip(m.SPLITS,['a','b','c']):
        save_jsonl(d/f'{split}.jsonl',[human_row(case,'same-family' if split!='final_test' else 'new-family',split)])
    v=m.audit_human_evidence(d)
    assert not v['family_disjoint'] and not v['human_evidence_ready_for_expert_review']
    assert any('Family leakage' in err for err in v['errors'])


def test_stage03_rejects_fake_synthetic_and_unverified_task_gold(tmp_path):
    d=tmp_path/'human';d.mkdir()
    row=human_row('a','fam-a','temperature_calibration')
    row['original_goal_provenance']='deterministic_programmatic_not_human'
    row['windows_postcondition_verified']=False
    save_jsonl(d/'temperature_calibration.jsonl',[row])
    v=m.audit_human_evidence(d)
    assert any('human-authored' in err for err in v['errors'])
    assert any('independent Windows' in err for err in v['errors'])
    assert not v['automatic_calibration_authorized']


def test_stage03_find_file_stays_unscored_and_splits_valid(tmp_path):
    d=tmp_path/'human';d.mkdir()
    for split,id in zip(m.SPLITS,['a','b','c']):
        save_jsonl(d/f'{split}.jsonl',[human_row(id,'family-'+id,split,intent='FIND_FILE')])
    v=m.audit_human_evidence(d)
    assert not v['errors'] and v['human_evidence_ready_for_expert_review']
    assert v['splits']['final_test']['scored_task_labels']=={}
    assert not v['automatic_calibration_authorized']
    broken=m.read_jsonl(d/'final_test.jsonl');broken[0]['q_task']=0.5
    save_jsonl(d/'final_test.jsonl',broken)
    assert any('must not carry neural Q_task' in err for err in m.audit_human_evidence(d)['errors'])


def test_stage03_rejects_duplicate_observed_ids(tmp_path):
    d=stage02_fixture(tmp_path)
    rows=m.read_jsonl(d/'OBSERVATIONS_qwen_confirmed.jsonl')
    save_jsonl(d/'OBSERVATIONS_qwen_confirmed.jsonl',rows+rows[:1])
    with pytest.raises(ValueError,match='Duplicate'):
        m.audit_stage02(d)
