"""Stage 03 Phase B: research-only R2 calibration, policy diagnostics and sealed test.

Fit uses ONLY temperature_calibration + policy_tuning. 'final' explicitly opens
final_test later with frozen candidate parameters. Never authorizes production.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime,timezone
import hashlib
import json
import math
from pathlib import Path

R2_SHA='7332cb41790fa7baa93289855d2c35d939c5fad36f806b0096a06758da8f7732'
R2_ID='sha256:'+R2_SHA
SCHEMA='v3-stage03-research-calibration-1'
BACKENDS=('qwen','t36')
R2_INTENTS=frozenset(('OPEN_APP','COPY_FILE','MOVE_FILE','RENAME_FILE','CREATE_FOLDER'))
MIN_SCORED=40
MIN_PER_CLASS=10
MIN_FAMILIES=10
MIN_POLICY_ACCEPTED=15
MAX_POLICY_FALSE_ACCEPT=0.05
MIN_COVERAGE=0.20


def digest(path:Path)->str:
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for buf in iter(lambda:stream.read(1<<20),b''):
            h.update(buf)
    return h.hexdigest()


def read_jsonl(path:Path)->list[dict]:
    if not Path(path).exists():return []
    with Path(path).open(encoding='utf-8') as stream:
        return [json.loads(line) for line in stream if line.strip()]


def validate_records(folder:Path)->dict:
    """Do not mislabel synthetic examples or mix checkpoints/backends/families."""
    folder=Path(folder)
    splits=('temperature_calibration','policy_tuning','final_test')
    rows={key:read_jsonl(folder/(key+'.jsonl')) for key in splits}
    seen, families, goal_families={},{},{}
    for split,items in rows.items():
        for row in items:
            if row.get('schema')!='v3-stage03-human-evidence-1':raise ValueError('Unexpected human evidence schema')
            if row.get('original_goal_provenance') not in ('human_written','human_spoken') or row.get('original_goal_human_reviewed') is not True:
                raise ValueError('Cannot calibrate with synthetic or unreviewed goals')
            if row.get('domain') not in ('real_user_text','real_user_speech'):
                raise ValueError('Unsupported evidence domain')
            cid,family=row.get('case_id'),row.get('family_id')
            if not isinstance(cid,str) or not cid or cid in seen:raise ValueError('Duplicated/invalid case ID')
            if not isinstance(family,str) or not family:raise ValueError('Invalid family ID')
            if family in families and families[family]!=split:raise ValueError('Family leakage across splits')
            seen[cid]=split;families[family]=split
            goal_hash=row.get('goal_sha256')
            if goal_hash:
                if goal_hash in goal_families and goal_families[goal_hash]!=family:
                    raise ValueError('Same goal appears across different families')
                goal_families[goal_hash]=family
            if row.get('backend') not in BACKENDS:raise ValueError('Unexpected backend')
            if row.get('intent') not in R2_INTENTS | {'FIND_FILE','NO_ACTION','OOS'}:raise ValueError('Invalid intent')
            if row.get('verifier_model_id')!=R2_ID:raise ValueError('Mixed/unverified R2 model SHA')
            if type(row.get('y_sem')) is not bool:raise ValueError('A human semantic label is required')
            for key in ('q_sem','q_task'):
                val=row.get(key)
                if val is not None and (type(val) not in (int,float) or not 0 <= val <= 1 or not math.isfinite(val)):
                    raise ValueError('Invalid neural score')
            if row['intent'] not in R2_INTENTS and (row.get('q_task') is not None or row.get('y_task') is not None):
                raise ValueError('Guard/search cannot receive R2 neural task gold')
            y=row.get('y_task')
            if y is not None:
                if type(y) is not bool or row.get('windows_postcondition_verified') is not True:
                    raise ValueError('Task gold without independent verified Windows postcondition')
            if row.get('execution_status') not in (None,'not_executed') and y is None:
                # An executed row may be UNKNOWN, but is not task ground truth.
                pass
    return rows


def examples(items:list[dict],backend:str,head:str)->list[tuple[float,bool,str]]:
    ykey='y_sem' if head=='sem' else 'y_task'
    qkey='q_sem' if head=='sem' else 'q_task'
    return [(float(r[qkey]),r[ykey],r['family_id']) for r in items
            if r['backend']==backend and r['intent'] in R2_INTENTS
            and type(r.get(qkey)) in (int,float) and type(r.get(ykey)) is bool
            and (head!='task' or r.get('windows_postcondition_verified') is True)]


def adequacy(vals:list[tuple],*,purpose:str)->dict:
    n=len(vals);positives=sum(y for _,y,_ in vals);negatives=n-positives
    nf=len({fam for _,_,fam in vals})
    okay=(n>=MIN_SCORED and positives>=MIN_PER_CLASS and negatives>=MIN_PER_CLASS and nf>=MIN_FAMILIES)
    return {'ready':okay,'n':n,'positive':positives,'negative':negatives,'families':nf,
            'requirements':{'min_n':MIN_SCORED,'min_each_class':MIN_PER_CLASS,'min_families':MIN_FAMILIES},
            'reason':None if okay else 'INSUFFICIENT_HUMAN_DOMAIN_EVIDENCE'}


def recalibrated(p:float,t:float)->float:
    p=min(1-1e-6,max(1e-6,p))
    logit=math.log(p/(1-p))
    z=max(-50,min(50,logit/t))
    return 1/(1+math.exp(-z))


def log_loss(values:list[tuple],t:float)->float:
    total=0.0
    for p,y,_ in values:
        q=min(1-1e-12,max(1e-12,recalibrated(p,t)))
        total+=-(math.log(q) if y else math.log1p(-q))
    return total/len(values)


def fit_temperature(values:list[tuple])->dict:
    if not adequacy(values,purpose='temperature')['ready']:
        raise ValueError('Insufficient evidence for temperature fitting')
    # Log-spaced deterministic grid search: scalar, no sklearn/SciPy dependency.
    grid=[math.exp(math.log(0.10)+i*(math.log(10)-math.log(0.10))/600) for i in range(601)]
    base=log_loss(values,1.0)
    temp=min(grid,key=lambda t:log_loss(values,t))
    return {'temperature':temp,'nll_before':base,'nll_after':log_loss(values,temp),
            'fit_records':len(values)}


def metrics(values:list[tuple],temperature:float,threshold:float)->dict:
    scored=[(recalibrated(p,temperature)>=threshold,y) for p,y,_ in values]
    accepted=[y for yes,y in scored if yes]
    tp=sum(accepted)
    fp=len(accepted)-tp
    n=len(values)
    return {'n':n,'accepted':len(accepted),'tp':tp,'fp':fp,
            'coverage':len(accepted)/n if n else None,
            'false_accept_among_accepts':fp/len(accepted) if accepted else None}


def choose_threshold(values:list[tuple],temp:float)->dict:
    candidates=[]
    for k in range(50,100):
        th=k/100
        m=metrics(values,temp,th)
        if (m['accepted']>=MIN_POLICY_ACCEPTED and
            m['coverage']>=MIN_COVERAGE and
            m['false_accept_among_accepts']<=MAX_POLICY_FALSE_ACCEPT):
            candidates.append((m['coverage'],-th,th,m))
    if not candidates:
        return {'available':False,'reason':'No threshold met the predefined risk/coverage/support constraints',
                'constraints':{'max_false_accept':MAX_POLICY_FALSE_ACCEPT,
                               'min_accepted':MIN_POLICY_ACCEPTED,'min_coverage':MIN_COVERAGE}}
    _,_,th,m=max(candidates)
    return {'available':True,'threshold':th,'policy_diagnostics':m,
            'constraints':{'max_false_accept':MAX_POLICY_FALSE_ACCEPT,
                           'min_accepted':MIN_POLICY_ACCEPTED,'min_coverage':MIN_COVERAGE}}


def _safe_output(path:Path)->Path:
    path=Path(path).absolute()
    parts=[x.lower() for x in path.parts]
    if not any(parts[i:i+4]==['artifacts','local','v3','stage03'] for i in range(len(parts)-3)):
        raise ValueError('Report out must be under ignored artifacts/local/v3/stage03')
    if path.exists():raise ValueError('Refusing overwrite existing report')
    return path


def fit(folder:Path,out:Path)->dict:
    rows=validate_records(folder)
    report={'schema':SCHEMA,'mode':'offline_fit_no_final_test_metrics',
            'created_utc':datetime.now(timezone.utc).isoformat(),
            'candidate_r2_sha256':R2_SHA,'r2_weights_changed':False,
            'find_file_retrained':False,'task_head_validated':False,
            'production_deployment_authorized':False,'policy_deployment_authorized':False,
            'source_sha256':{s:digest(Path(folder)/(s+'.jsonl')) if (Path(folder)/(s+'.jsonl')).exists() else None
                             for s in ('temperature_calibration','policy_tuning')},
            'backends':{},
            'limitations':['Human confirmation can be selected; real task risk remains biased',
                           'Synthetic Stage02 data excluded; no production threshold update']}
    enough_for_joint=True
    for backend in BACKENDS:
        heads={}
        for head in ('sem','task'):
            train=examples(rows['temperature_calibration'],backend,head)
            tune=examples(rows['policy_tuning'],backend,head)
            a,b=adequacy(train,purpose='temperature'),adequacy(tune,purpose='policy')
            h={'temperature_split':a,'policy_split':b,'eligible_for_exploratory_fit':a['ready'] and b['ready']}
            if h['eligible_for_exploratory_fit']:
                f=fit_temperature(train)
                h['temperature_fit']=f
                h['policy_selection']=choose_threshold(tune,f['temperature'])
            else:
                h['policy_selection']={'available':False,'reason':'INSUFFICIENT_HUMAN_DOMAIN_EVIDENCE'}
            heads[head]=h
            if not (a['ready'] and b['ready'] and h['policy_selection']['available']):
                enough_for_joint=False
        report['backends'][backend]=heads
    report['status']=('RESEARCH_CANDIDATE_REVIEW_REQUIRED' if enough_for_joint
                      else 'COLLECT_MORE_INDEPENDENT_EVIDENCE')
    # A fitted research policy is NOT a production policy even if adequacy passes.
    out=_safe_output(out)
    out.mkdir(parents=True)
    (out/'STAGE03_CALIBRATION_CANDIDATE.json').write_text(json.dumps(report,indent=2,sort_keys=True)+'\n',encoding='utf-8')
    return report


def final_test(folder:Path,candidate_file:Path,out:Path)->dict:
    """Consume sealed final-test records without fitting or choosing new thresholds."""
    rows=validate_records(folder)
    model=json.loads(Path(candidate_file).read_text(encoding='utf-8'))
    if model.get('schema')!=SCHEMA or model.get('candidate_r2_sha256')!=R2_SHA:
        raise ValueError('Wrong candidate version/R2 checkpoint')
    for split,oldsha in model.get('source_sha256',{}).items():
        path=Path(folder)/(split+'.jsonl')
        if oldsha!=(digest(path) if path.is_file() else None):
            raise ValueError('Calibration or policy dataset changed since fit')
    result={'schema':SCHEMA,'mode':'locked_final_test_only',
            'candidate_sha256':digest(Path(candidate_file)),
            'final_test_sha256':digest(Path(folder)/'final_test.jsonl'),
            'production_deployment_authorized':False,'task_head_validated':False,
            'backends':{},'status':'RESEARCH_FINAL_TEST_WITH_LIMITATIONS'}
    for backend in BACKENDS:
        result['backends'][backend]={}
        for head in ('sem','task'):
            stage=model['backends'][backend][head]
            vals=examples(rows['final_test'],backend,head)
            adequate=adequacy(vals,purpose='final_test')
            if adequate['ready'] and stage['policy_selection']['available']:
                temp=stage['temperature_fit']['temperature']
                th=stage['policy_selection']['threshold']
                result['backends'][backend][head]={'support':adequate,'evaluation':metrics(vals,temp,th),
                                                    'locked_temperature':temp,'locked_threshold':th}
            else:
                result['backends'][backend][head]={'support':adequate,'evaluation':None,
                                                    'reason':'INSUFFICIENT_HOLDOUT_OR_POLICY'}
    if any(v['evaluation'] is None for backend in BACKENDS for v in result['backends'][backend].values()):
        result['status']='FINAL_TEST_NOT_FULLY_EVALUABLE'
    out=_safe_output(out)
    out.mkdir(parents=True)
    (out/'STAGE03_LOCKED_FINAL_TEST.json').write_text(json.dumps(result,indent=2,sort_keys=True)+'\n',encoding='utf-8')
    return result


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='command',required=True)
    a=sub.add_parser('fit',help='Use ONLY calibration + policy split; never final test for selection')
    a.add_argument('--human-evidence',required=True,type=Path)
    a.add_argument('--out',required=True,type=Path)
    f=sub.add_parser('final-test',help='Evaluate locked candidate on final split, no retuning')
    f.add_argument('--human-evidence',required=True,type=Path)
    f.add_argument('--candidate',required=True,type=Path)
    f.add_argument('--out',required=True,type=Path)
    args=parser.parse_args(argv)
    if args.command=='fit':res=fit(args.human_evidence,args.out)
    else:res=final_test(args.human_evidence,args.candidate,args.out)
    print(json.dumps(res,indent=2,ensure_ascii=False))

if __name__=='__main__':
    main()
