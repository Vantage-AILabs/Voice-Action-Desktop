"""Portable checks for the unattended, NON-HUMAN Stage03 research harness."""
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import uuid
import types

import pytest

SRC=Path(__file__).resolve().parents[2] / 'scripts' / 'v3_stage03_auto_benchmark.py'
spec=importlib.util.spec_from_file_location('v3_stage03_auto_benchmark',SRC)
m=importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def fixture(tmp_path, count=2):
    output=tmp_path/'artifacts'/'local'/'v3'/'stage03'/'run'
    output.mkdir(parents=True)
    scratch=Path(tempfile.gettempdir())/('v3_stage03_auto_'+uuid.uuid4().hex[:12])
    scratch.mkdir()
    for backend in m.BACKENDS:
        (scratch/backend).mkdir()
    rows=list(m.cases(count,'Notepad'))
    sf=output/'SCENARIOS.jsonl'
    sf.write_text(''.join(json.dumps(row)+'\n' for row in rows),encoding='utf-8')
    (output/'LOCK.json').write_text(json.dumps({'schema':m.SCHEMA,'scenario_sha256':m.sha(sf),
        'count':len(rows),'scratch':str(scratch)}),encoding='utf-8')
    return output, scratch, rows


def test_frozen_cases_include_negative_guard_and_family_disjoint():
    rows=list(m.cases(12,'Notepad'))
    assert len(rows)==120 and len({r['case_id'] for r in rows})==120
    assert {r['intent'] for r in rows}==set(m.INTENTS)
    assert sum(r['intent']=='NO_ACTION' for r in rows)==36
    assert all(r['label_provenance']=='synthetic_frozen_oracle_not_independent_human' for r in rows)
    by_family={}
    for r in rows:
        if r['family_id'] in by_family:assert by_family[r['family_id']]==r['split']
        by_family[r['family_id']]=r['split']
    assert set(by_family.values())=={'calibration','policy','holdout'}


def test_oracle_grounded_copy_and_wrong_entity(tmp_path):
    rows=list(m.cases(1,'Notepad'))
    row=next(r for r in rows if r['intent']=='COPY_FILE')
    root=tmp_path/'qwen'
    base=(root/row['case_dir']).resolve()
    eid=lambda p:'fs_'+hashlib.sha256(str(p).encode()).hexdigest()[:24]
    p={'intent':'COPY_FILE','resolution_status':'complete',
       'arguments':{'source_id':eid(base/row['source_file']),
                    'destination_id':eid(base/row['destination_folder'])}}
    assert m.oracle(row,p,root,{'entities':[]})
    p['arguments']['destination_id']='fs_wrong'
    assert not m.oracle(row,p,root,{'entities':[]})


def test_oracle_negative_guard_and_wrong_intent(tmp_path):
    row=next(r for r in m.cases(1,'Notepad') if r['intent']=='NO_ACTION')
    assert m.oracle(row,{'intent':'NO_ACTION','arguments':{}},tmp_path,{})
    assert not m.oracle(row,{'intent':'COPY_FILE','arguments':{}},tmp_path,{})
    assert not m.oracle(row,{'intent':'NO_ACTION','arguments':{'source_id':'a'}},tmp_path,{})


def test_safe_output_never_accepts_user_root(tmp_path):
    with pytest.raises(ValueError,match='Output must be'):
        m._output(tmp_path/'user_documents')


def test_lock_tamper_detected(tmp_path):
    out,root,rows=fixture(tmp_path)
    try:
        got,_=m.load_run(out)
        assert len(got)==len(rows)
        with (out/'SCENARIOS.jsonl').open('a') as f:f.write('{}\n')
        with pytest.raises(ValueError,match='lock invalid'):
            m.load_run(out)
    finally:
        root.rmdir() if not list(root.iterdir()) else None


def test_no_task_gold_even_with_positive_semantic(tmp_path):
    out,root,rows=fixture(tmp_path)
    record={'case_id':rows[0]['case_id'],'backend':'qwen','split':rows[0]['split'],
            'oracle_semantic_match':True,'q_sem':0.9,'q_task_diagnostic_only':0.98,
            'y_task':None,'execution_status':'not_executed',
            'r2_model_id':'sha256:'+m.R2_SHA,'oracle_is_synthetic':True,'error_type':None}
    (out/'OBSERVATIONS_qwen.jsonl').write_text(json.dumps(record)+'\n')
    report=m.summarize(out)
    assert report['q_task_ground_truth_n']==0
    assert report['status']=='INCOMPLETE_SYNTHETIC_REGRESSION'
    assert not report['production_deployment_authorized']
    assert report['backends']['qwen']['splits'][rows[0]['split']]['n_sem_scored']==1


def test_fake_real_task_ground_truth_rejected(tmp_path):
    out,root,rows=fixture(tmp_path)
    record={'case_id':rows[0]['case_id'],'backend':'qwen','split':rows[0]['split'],
            'oracle_semantic_match':True,'q_sem':0.9,'y_task':True,
            'execution_status':'not_executed','r2_model_id':'sha256:'+m.R2_SHA}
    (out/'OBSERVATIONS_qwen.jsonl').write_text(json.dumps(record)+'\n')
    with pytest.raises(ValueError,match='task masking'):
        m.summarize(out)


def test_fake_model_id_rejected(tmp_path):
    out,root,rows=fixture(tmp_path)
    record={'case_id':rows[0]['case_id'],'backend':'qwen','split':rows[0]['split'],
            'oracle_semantic_match':True,'q_sem':0.9,'y_task':None,
            'execution_status':'not_executed','r2_model_id':'sha256:not-r2'}
    (out/'OBSERVATIONS_qwen.jsonl').write_text(json.dumps(record)+'\n')
    with pytest.raises(ValueError,match='model identity'):
        m.summarize(out)


def test_no_writes_to_preexisting_directory(tmp_path, monkeypatch):
    monkeypatch.setattr(m, 'os', types.SimpleNamespace(name='nt'))
    d=tmp_path/'artifacts'/'local'/'v3'/'stage03'/'run'
    d.mkdir(parents=True)
    with pytest.raises(FileExistsError):m.initialize(d)


def test_synthetic_brier_only_labeled_examples():
    r=[{'q_sem':0.9,'oracle_semantic_match':True},
       {'q_sem':0.8,'oracle_semantic_match':False},
       {'q_sem':None,'oracle_semantic_match':True}]
    v=m.summarise_head(r)
    assert v['n_sem_scored']==2 and v['negative']==1
    assert abs(v['brier_raw_synthetic']-(0.01+0.64)/2)<1e-10


def test_unattended_run_uses_prepare_only_and_never_executes(tmp_path,monkeypatch):
    """Simulate both loaded backends: no UI input(), no execute(), no user-root writes."""
    import types
    import sys
    out,scratch,rows=fixture(tmp_path,count=1)
    monkeypatch.setattr(m,'os',types.SimpleNamespace(name='nt'))
    config=tmp_path/'desktop-config.json'
    config.write_text(json.dumps({'models':{'qwen':{'path':'fake'},
                                            'distilbert':{'path':'fake'},
                                            'verifier':{'path':'fake'}},
                                  'apps':{'entities':[]}}))
    counts={'prepare':0,'execute':0,'cancel':0}
    class DummyModels:
        def __init__(self):self.loaded={}
        def load(self,name,spec):
            self.loaded[name]=types.SimpleNamespace(model_id='sha256:'+m.R2_SHA)
        def unload(self):pass
    class DummyService:
        def __init__(self,models,config):
            assert all('v3_stage03_auto_' in x for x in config['roots'])
        def prepare(self,*,text):
            counts['prepare']+=1
            return {'observation':{'action_proposal':{'intent':'NO_ACTION','arguments':{}},
                                   'verifier_result':{'status':'invalid_identity_or_non_scoring_intent'}}}
        def cancel(self):counts['cancel']+=1
        def execute(self,*args):
            counts['execute']+=1
            raise AssertionError('Never execute() in automatic Stage03!')
    mod_models=types.ModuleType('src.desktop_app.models');mod_models.Models=DummyModels
    mod_service=types.ModuleType('src.desktop_app.service');mod_service.DesktopService=DummyService
    mod_gui=types.ModuleType('src.desktop_app.gui');mod_gui.config_path=lambda:config
    src=types.ModuleType('src');src.__path__=[]
    app=types.ModuleType('src.desktop_app');app.__path__=[]
    for name,module in [('src',src),('src.desktop_app',app),('src.desktop_app.models',mod_models),
                        ('src.desktop_app.service',mod_service),('src.desktop_app.gui',mod_gui)]:
        monkeypatch.setitem(sys.modules,name,module)
    result=m.run(out,config_file=config)
    assert counts['prepare']==len(rows)*2
    assert counts['cancel']==len(rows)*2
    assert counts['execute']==0
    assert result['q_task_ground_truth_n']==0
    assert result['status']=='SYNTHETIC_REGRESSION_COMPLETE_NOT_REAL_DOMAIN_VALIDATED'
    assert result['backends']['qwen']['recorded']==len(rows)
    assert result['backends']['t36']['recorded']==len(rows)
    assert not result['task_head_validated']
