"""Unattended, strictly read-only Stage03 synthetic-domain regression benchmark.

No human labels are produced or claimed. No execute(), confirmation, or writes to
user-approved workspace roots. R2 is SHA locked. Reports never authorize deployment.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import stat
import tempfile
import uuid

R2_SHA = '7332cb41790fa7baa93289855d2c35d939c5fad36f806b0096a06758da8f7732'
SCHEMA = 'v3-stage03-automated-synthetic-regression-1'
INTENTS = ('OPEN_APP', 'COPY_FILE', 'MOVE_FILE', 'RENAME_FILE',
           'CREATE_FOLDER', 'FIND_FILE', 'NO_ACTION', 'OOS')
BACKENDS = ('qwen', 't36')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def split(family):
    n = int.from_bytes(hashlib.sha256(('stage03-auto-v1:'+family).encode()).digest()[:8], 'big') % 100
    return 'calibration' if n < 50 else ('policy' if n < 75 else 'holdout')


def _reject_link(path):
    for p in (Path(path), *Path(path).parents):
        if p.exists() or p.is_symlink():
            s = p.lstat()
            if p.is_symlink() or stat.S_ISLNK(s.st_mode) or getattr(s,'st_file_attributes',0) & 0x400:
                raise ValueError('Refusing symlink or Windows junction component')


def _output(path):
    path = Path(path).absolute()
    p = [x.lower() for x in path.parts]
    if not any(p[i:i+4] == ['artifacts','local','v3','stage03'] for i in range(len(p)-3)):
        raise ValueError('Output must be under ignored artifacts/local/v3/stage03')
    _reject_link(path)
    return path


def _scratch(path):
    path = Path(path).absolute()
    root = (path if path.name.startswith('v3_stage03_auto_') else
            path.parent if path.name in BACKENDS and path.parent.name.startswith('v3_stage03_auto_') else None)
    if root is None:
        raise ValueError('Only specially named Stage03 scratch roots or their backend children are allowed')
    _reject_link(path)
    if not path.resolve().is_relative_to(Path(tempfile.gettempdir()).resolve()):
        raise ValueError('Scratch must be inside current Windows TEMP')
    return path


def cases(families, app):
    """Deterministic, clearly synthetic independent template families and challenge cases."""
    if not 1 <= families <= 50:
        raise ValueError('families must be 1..50')
    if not app or len(app)>80 or any(c in app for c in '\r\n\\/'):
        raise ValueError('Invalid approved app name')
    for k in range(families):
        fam = 'a03-family-%04d' % k
        variant = k % 4
        for typ in range(10):
            index = k*10 + typ
            tag = '%04d' % index
            source = f's03_document_{tag}.txt'
            target = f'Target_{tag}'
            archive = f'Archive_{tag}'
            renamed = f's03_renamed_{tag}.txt'
            folder = f'S03_New_{tag}'
            cmds = [
                [f'Open {app}', f'Please launch {app}', f'Start {app}', f'Could you open {app}'][variant],
                [f'Copy {source} to {target}', f'Make a copy of {source} in {target}', f'Please duplicate {source} into {target}', f'Copy the file {source} into {target}'][variant],
                [f'Move {source} to {archive}', f'Put {source} into {archive}', f'Please move the file {source} into {archive}', f'Transfer {source} to {archive}'][variant],
                [f'Rename {source} to {renamed}', f'Change the name of {source} to {renamed}', f'Please rename the file {source} as {renamed}', f'Rename the file {source} to {renamed}'][variant],
                [f'Create a folder named {folder} in {target}', f'Make a new folder called {folder} inside {target}', f'Create {folder} as a folder inside {target}', f'Please create folder {folder} in {target}'][variant],
                f'Find {source}',
                f'Do not copy {source} into {target}',
                f'Send an email about ticket {tag} to the office',
                f'Do not rename {source} to {renamed}',
                f'Do not create folder {folder} inside {target}',
            ]
            expected_intent = ('OPEN_APP','COPY_FILE','MOVE_FILE','RENAME_FILE',
                               'CREATE_FOLDER','FIND_FILE','NO_ACTION','OOS',
                               'NO_ACTION','NO_ACTION')[typ]
            expected = {
                'OPEN_APP': {'app_name': app},
                'COPY_FILE': {'source': source, 'target_folder': target},
                'MOVE_FILE': {'source': source, 'target_folder': archive},
                'RENAME_FILE': {'source': source, 'new_name': renamed},
                'CREATE_FOLDER': {'target_folder': target, 'new_name': folder},
                'FIND_FILE': {'query': source},
                'NO_ACTION': {}, 'OOS': {},
            }[expected_intent]
            yield {'case_id':f'a03-{tag}', 'family_id':fam, 'split':split(fam),
                   'intent':expected_intent, 'command':cmds[typ], 'expected':expected,
                   'case_dir':f'case_{tag}', 'source_file':source,
                   'destination_folder':target, 'archive_folder':archive,
                   'original_goal_provenance':'deterministic_programmatic_not_human',
                   'label_provenance':'synthetic_frozen_oracle_not_independent_human'}


def initialize(out, *, families=12, app='Notepad'):
    if os.name != 'nt':
        raise OSError('Initial Windows fixtures must be created on Windows')
    out = _output(out)
    if out.exists():
        raise FileExistsError('Choose a new output path; will not overwrite previous runs')
    root = _scratch(Path(tempfile.gettempdir())/('v3_stage03_auto_'+uuid.uuid4().hex[:12]))
    rows = list(cases(families, app))
    root.mkdir(parents=False)
    out.mkdir(parents=True)
    for backend in BACKENDS:
        base = root/backend
        base.mkdir()
        for row in rows:
            d=base/row['case_dir']
            d.mkdir()
            (d/row['destination_folder']).mkdir()
            (d/row['archive_folder']).mkdir()
            (d/row['source_file']).write_text('Stage03 disposable synthetic fixture '+row['case_id']+'\n',encoding='utf-8')
    scenario_file=out/'SCENARIOS.jsonl'
    with scenario_file.open('x',encoding='utf-8') as f:
        for row in rows:
            f.write(json.dumps(row,sort_keys=True,ensure_ascii=False)+'\n')
    lock={'schema':SCHEMA, 'created_utc':datetime.now(timezone.utc).isoformat(),
          'scenario_sha256':sha(scenario_file),'count':len(rows),'scratch':str(root),
          'weights_changed':False,'task_head_validated':False,
          'production_deployment_authorized':False,'auto_execution':False,
          'labels_are_human':False,'task_postcondition_known':0}
    (out/'LOCK.json').write_text(json.dumps(lock,indent=2,sort_keys=True)+'\n',encoding='utf-8')
    return {'out':str(out),'scenarios_per_backend':len(rows),'scratch':str(root),
            'status':'SYNTHETIC_ONLY_READ_ONLY_READY'}


def read_rows(path):
    if not path.is_file():
        return []
    with path.open(encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


def load_run(out):
    out = _output(out)
    lock=json.loads((out/'LOCK.json').read_text(encoding='utf-8'))
    rows=read_rows(out/'SCENARIOS.jsonl')
    if (lock.get('schema')!=SCHEMA or sha(out/'SCENARIOS.jsonl')!=lock.get('scenario_sha256')
        or len(rows)!=lock.get('count') or len({r['case_id'] for r in rows})!=len(rows)
        or any(r.get('original_goal_provenance')!='deterministic_programmatic_not_human' for r in rows)):
        raise ValueError('Frozen synthetic scenario lock invalid')
    scratch=_scratch(lock['scratch'])
    if not scratch.is_dir():
        raise ValueError('Scratch fixture missing; do not recreate using old evidence')
    return rows,scratch


def oracle(row,proposal,root,apps):
    """Strict synthetic reference with frozen source/destination, NOT human gold."""
    if not isinstance(proposal,dict) or proposal.get('intent')!=row['intent']:
        return False
    intent=row['intent']
    args=proposal.get('arguments') or {}
    if intent in ('NO_ACTION','OOS'):
        return not any(args.values())
    if proposal.get('resolution_status')!='complete':
        return False
    exp=row['expected']
    if intent=='OPEN_APP':
        return any(e.get('entity_type')=='app' and e.get('active',True)
                   and e.get('entity_id')==args.get('app_id')
                   and e.get('name','').casefold()==exp['app_name'].casefold()
                   for e in apps.get('entities',[]))
    if intent=='FIND_FILE':
        return str(args.get('query','')).casefold()==exp['query'].casefold()
    base=(root/row['case_dir']).resolve()
    def eid(path): return 'fs_'+hashlib.sha256(str(path).encode()).hexdigest()[:24]
    if intent=='CREATE_FOLDER':
        return args.get('destination_id')==eid(base/exp['target_folder']) and args.get('new_name')==exp['new_name']
    if args.get('source_id')!=eid(base/exp['source']):return False
    if intent=='RENAME_FILE':return args.get('new_name')==exp['new_name']
    return args.get('destination_id')==eid(base/exp['target_folder'])


def run(out, *, config_file=None):
    if os.name != 'nt':
        raise OSError('Models must run on local Windows with configured releases')
    rows,scratch=load_run(out)
    from src.desktop_app.gui import config_path
    from src.desktop_app.models import Models
    from src.desktop_app.service import DesktopService
    saved=json.loads((Path(config_file) if config_file else config_path()).read_text(encoding='utf-8'))
    for backend in BACKENDS:
        file=_output(out)/f'OBSERVATIONS_{backend}.jsonl'
        old=read_rows(file)
        existing={r['case_id'] for r in old}
        if len(existing)!=len(old) or not existing <= {r['case_id'] for r in rows}:
            raise ValueError('Duplicated or unexpected existing evidence rows')
        if len(existing)==len(rows):
            print(f'[{backend}] already fully recorded; skipping model reload')
            continue
        models=Models()
        try:
            key='qwen' if backend=='qwen' else 'distilbert'
            models.load(key,saved['models'][key]); models.load('verifier',saved['models']['verifier'])
            mid=getattr(models.loaded['verifier'],'model_id',None)
            if mid!='sha256:'+R2_SHA:
                raise ValueError('R2 SHA lock mismatch; do not score with a different model')
            root=_scratch(scratch/backend)
            cfg={'roots':[str(root)],'apps':saved['apps'],
                 'nlu_mode':'qwen_only' if backend=='qwen' else 'distilbert_only'}
            with file.open('a',encoding='utf-8',buffering=1) as sink:
                for j,row in enumerate(rows,1):
                    if row['case_id'] in existing:continue
                    service=DesktopService(models,cfg)
                    try:
                        try:
                            response=service.prepare(text=row['command'])
                            obs=response.get('observation') or {}
                            prop=obs.get('action_proposal')
                            verifier=obs.get('verifier_result') or {}
                            gold=oracle(row,prop,root,saved['apps'])
                            result={'case_id':row['case_id'],'backend':backend,'split':row['split'],
                                    'intent':row['intent'],'proposal_intent':(prop or {}).get('intent'),
                                    'oracle_semantic_match':bool(gold),
                                    'oracle_is_synthetic':True,
                                    'q_sem':verifier.get('q_sem') if (prop or {}).get('intent') in INTENTS[:5] else None,
                                    'q_task_diagnostic_only':verifier.get('q_task') if (prop or {}).get('intent') in INTENTS[:5] else None,
                                    'y_task':None,'execution_status':'not_executed',
                                    'r2_model_id':mid,'verifier_status':verifier.get('status'),
                                    'error_type':None}
                        except Exception as exc:
                            result={'case_id':row['case_id'],'backend':backend,'split':row['split'],
                                    'intent':row['intent'],'oracle_semantic_match':None,
                                    'q_sem':None,'q_task_diagnostic_only':None,
                                    'y_task':None,'execution_status':'not_executed',
                                    'r2_model_id':mid,'error_type':type(exc).__name__}
                    finally:
                        service.cancel()
                    sink.write(json.dumps(result,sort_keys=True,ensure_ascii=False)+'\n')
                    if j%20==0:print(f'[{backend}] {j}/{len(rows)} complete (never executed)')
        finally:
            models.unload()
    return summarize(out)


def summarise_head(records):
    scored=[r for r in records if type(r.get('q_sem')) in (float,int) and type(r.get('oracle_semantic_match')) is bool]
    positive=sum(r['oracle_semantic_match'] for r in scored)
    negative=len(scored)-positive
    brier=sum((r['q_sem']-int(r['oracle_semantic_match']))**2 for r in scored)/len(scored) if scored else None
    tp=sum(r['q_sem']>=0.5 and r['oracle_semantic_match'] for r in scored)
    fp=sum(r['q_sem']>=0.5 and not r['oracle_semantic_match'] for r in scored)
    fn=sum(r['q_sem']<0.5 and r['oracle_semantic_match'] for r in scored)
    tn=sum(r['q_sem']<0.5 and not r['oracle_semantic_match'] for r in scored)
    return {'n_total':len(records),'n_sem_scored':len(scored),'positive':positive,'negative':negative,
            'tp':tp,'fp':fp,'fn':fn,'tn':tn,
            'f1':(2*tp/(2*tp+fp+fn)) if 2*tp+fp+fn else None,
            'false_accept_among_accepts':fp/(tp+fp) if tp+fp else None,
            'brier_raw_synthetic':brier,
            'unscored_or_error':len(records)-len(scored),
            'interpretation':'synthetic generated-goal oracle only; not independent human gold'}


def summarize(out):
    rows,_=load_run(out)
    known={r['case_id']:r for r in rows}
    out=_output(out)
    report={'schema':SCHEMA,'created_utc':datetime.now(timezone.utc).isoformat(),
            'mode':'automated_synthetic_domain_regression_no_human_gold',
            'r2_weights_changed':False,'find_file_retrained':False,
            'task_head_validated':False,'production_deployment_authorized':False,
            'temperature_calibration_authorized_for_real_domain':False,
            'q_task_ground_truth_n':0,'backends':{},
            'limitations':['All original goals and reference answers are programmatic synthetic, not independent human commands.',
                           'No Windows actions executed: Q_task remains UNKNOWN; task confidence cannot be calibrated.',
                           'Do not deploy thresholds or claim real-domain false-accept risk from these results.']}
    for b in BACKENDS:
        obs=read_rows(out/f'OBSERVATIONS_{b}.jsonl')
        ids=[r.get('case_id') for r in obs]
        if len(ids)!=len(set(ids)) or set(ids)-set(known):
            raise ValueError('Duplicate or unexpected observation case IDs')
        for r in obs:
            if (r.get('backend')!=b or r.get('r2_model_id')!='sha256:'+R2_SHA
                or r.get('split')!=known[r['case_id']]['split'] or r.get('execution_status')!='not_executed'
                or r.get('y_task') is not None or r.get('oracle_is_synthetic',True) is not True):
                raise ValueError('Invalid provenance, model identity, task masking or split in observation')
            for key in ('q_sem','q_task_diagnostic_only'):
                q=r.get(key)
                if q is not None and (type(q) not in (int,float) or not 0<=q<=1):
                    raise ValueError('Invalid probability')
        groups={s:[r for r in obs if r['split']==s] for s in ('calibration','policy','holdout')}
        by_intent={}
        for intent in INTENTS:
            subset=[r for r in obs if known[r['case_id']]['intent']==intent]
            by_intent[intent]={'n':len(subset),
                               'exact_matches':sum(r.get('oracle_semantic_match') is True for r in subset),
                               'mismatches':sum(r.get('oracle_semantic_match') is False for r in subset),
                               'errors':sum(bool(r.get('error_type')) for r in subset)}
        report['backends'][b]={'recorded':len(obs),'missing':len(rows)-len(obs),
                               'errors':dict(Counter(r['error_type'] for r in obs if r.get('error_type'))),
                               'splits':{s:summarise_head(g) for s,g in groups.items()},
                               'per_intent_oracle':by_intent,
                               'synthetic_exact_proposal_matches':sum(r.get('oracle_semantic_match') is True for r in obs)}
    if not all(report['backends'][b]['missing']==0 for b in BACKENDS):
        report['status']='INCOMPLETE_SYNTHETIC_REGRESSION'
    elif any(report['backends'][b]['errors'] for b in BACKENDS):
        report['status']='SYNTHETIC_REGRESSION_COMPLETE_WITH_ERRORS_NOT_VALIDATED'
    else:
        report['status']='SYNTHETIC_REGRESSION_COMPLETE_NOT_REAL_DOMAIN_VALIDATED'
    dest=out/('STAGE03_AUTO_REPORT_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')+'.json')
    with dest.open('x',encoding='utf-8') as f:json.dump(report,f,ensure_ascii=False,sort_keys=True,indent=2)
    report['report_path']=str(dest)
    return report


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='action',required=True)
    a=sub.add_parser('run-all',help='Create new disposable fixtures and observe Qwen and T36 once each, no manual confirmation')
    a.add_argument('--out',required=True,type=Path)
    a.add_argument('--families',type=int,default=12)
    a.add_argument('--app-name',default='Notepad')
    a.add_argument('--config-file',type=Path)
    b=sub.add_parser('resume',help='Resume a partial run without changing its frozen scenario IDs')
    b.add_argument('--out',required=True,type=Path)
    b.add_argument('--config-file',type=Path)
    c=sub.add_parser('report',help='Audit an existing automated regression without running models')
    c.add_argument('--out',required=True,type=Path)
    x=p.parse_args(argv)
    if x.action=='run-all':
        print(json.dumps(initialize(x.out,families=x.families,app=x.app_name),ensure_ascii=False,indent=2))
        output=run(x.out,config_file=x.config_file)
    elif x.action=='resume':output=run(x.out,config_file=x.config_file)
    else:output=summarize(x.out)
    print(json.dumps(output,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
