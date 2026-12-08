"""Audit V3.1 saved scores. This never retrains or accesses Windows.

Policy must not be promoted merely because policy_tuning has zero observed errors.
"""
from __future__ import annotations
import csv
import json
import math
from pathlib import Path
from collections import Counter
from datetime import datetime,timezone

SPLITS=('verifier_reserve','model_select','temperature_calibration','policy_tuning','final_test')
AUDIT_SPLITS=('verifier_reserve','model_select','temperature_calibration')
GRID=(.5,.6,.7,.8,.85,.9,.93,.95,.97,.98,.99,.995)

def wilson_upper(wrong,total,z=1.6448536269514722):
    if not total:return 1.0
    p=wrong/total
    den=1+z*z/total
    return min(1.,(p+z*z/(2*total)+z*math.sqrt(p*(1-p)/total+z*z/(4*total*total)))/den)

def analyze(rows,target=.01):
    usable=[r for r in rows if r.get('origin')=='programmatic_pair'
       and r.get('virtual_check')=='pass' and r.get('split') in SPLITS
       and r.get('y_sem') in (0,1) and r.get('y_task') in (0,1)
       and type(r.get('q_sem_synthetic')) in (int,float)
       and type(r.get('q_task_conditional')) in (int,float)
       and math.isfinite(r['q_sem_synthetic']) and math.isfinite(r['q_task_conditional'])]
    by_split={s:[r for r in usable if r['split']==s] for s in SPLITS}
    assert all(by_split[s] for s in SPLITS),'Expected all 5 V3.1 evaluation splits.'
    audit=[]
    for ts in GRID:
        for tt in GRID:
            counts={}
            for split,records in by_split.items():
                chosen=[r for r in records if r['q_sem_synthetic']>=ts and r['q_task_conditional']>=tt]
                wrong=sum(not(r['y_sem']==1 and r['y_task']==1) for r in chosen)
                counts[split]={'eligible':len(records),'accepted':len(chosen),'wrong':wrong,
                    'risk':wrong/len(chosen) if chosen else None,'coverage':len(chosen)/len(records),
                    'upper_95_one_sided':wilson_upper(wrong,len(chosen))}
            tune=counts['policy_tuning']
            # Avoid threshold candidates with no evidence. A 1% target needs
            # enough supported decisions for a meaningful upper confidence limit.
            statistically_supported=tune['accepted']>=30 and tune['upper_95_one_sided']<=target
            cross_split_stable=all(counts[s]['accepted']>=30 and counts[s]['upper_95_one_sided']<=target for s in AUDIT_SPLITS)
            audit.append({'threshold_sem':ts,'threshold_task':tt,
              'policy_tuning_supported':statistically_supported,
              'audit_stable':cross_split_stable,'counts':counts})
    # If any candidate passes the audited rule, it still requires new independent
    # natural-data verification: the current corpus has already been inspected.
    candidates=[a for a in audit if a['policy_tuning_supported'] and a['audit_stable']]
    observed_best=max(candidates,key=lambda a:a['counts']['policy_tuning']['coverage']) if candidates else None
    baseline=next(x for x in audit if x['threshold_sem']==.7 and x['threshold_task']==.7)
    return {
      'profile':'synthetic_text_only_virtual_workspace_v3_2',
      'source':'V3.1 saved scores_v3_1.jsonl',
      'total_source_rows':len(rows),'evaluated_eligible_rows':len(usable),
      'per_split_eligible':{k:len(v) for k,v in by_split.items()},
      'target_wrong_accept_risk':target,'confidence':'Wilson one-sided 95% (illustrative only; synthetic families correlated)',
      'baseline_v3_1_thresholds':{'sem':.7,'task':.7,'counts':baseline['counts']},
      'threshold_pairs_examined':len(audit),
      'candidate_count_passing_tuning_and_audit':len(candidates),
      'best_audited_candidate':{k:v for k,v in observed_best.items() if k!='counts'} if observed_best else None,
      'research_auto_accept_enabled':False, 'execution_authorized':False,
      'route_default':'review',
      'reason':'No validated transfer from synthetic policy to live Windows; previously inspected splits cannot certify deployment.',
      'notes':['Scores were produced by V3.1; neural weights are unchanged.',
               'Only programmatic_pair virtual PASS observations are comparable across splits.',
               'Missing/ambiguous/stale evidence never receives automatic acceptance.',
               'A registry exact match is not OS existence/permission evidence.',
               'FIND_FILE and unscored Q_task remain unsupported.',
               'Final_test was inspected in earlier iterations and is retrospective.'],
      'threshold_audit':audit}

def main(scores_path,output_dir):
    rows=[json.loads(line) for line in Path(scores_path).read_text(encoding='utf-8').splitlines() if line.strip()]
    result=analyze(rows)
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=True)
    (out/'policy_audit_v3_2.json').write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf-8')
    summary={k:v for k,v in result.items() if k!='threshold_audit'}
    (out/'summary_v3_2.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf-8')
    (out/'policy_v3_2.json').write_text(json.dumps({'profile':result['profile'],
        'research_auto_accept_enabled':False,'execution_authorized':False,
        'default_route':'review','wrong_accept_target':result['target_wrong_accept_risk'],
        'policy_promoted':False,'reason':result['reason']},indent=2),encoding='utf-8')
    with (out/'thresholds_v3_2.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.writer(f);writer.writerow(['sem','task','tuning_accepted','tuning_wrong','tuning_upper95','model_select_wrong','calibration_wrong','reserve_wrong','stable'])
        for a in result['threshold_audit']:
            c=a['counts'];writer.writerow([a['threshold_sem'],a['threshold_task'],c['policy_tuning']['accepted'],
                c['policy_tuning']['wrong'],round(c['policy_tuning']['upper_95_one_sided'],6),
                c['model_select']['wrong'],c['temperature_calibration']['wrong'],c['verifier_reserve']['wrong'],
                a['policy_tuning_supported'] and a['audit_stable']])
    return summary

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('scores');parser.add_argument('output_dir');p=parser.parse_args()
    print(json.dumps(main(p.scores,p.output_dir),indent=2))
