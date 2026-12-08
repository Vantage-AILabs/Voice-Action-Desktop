"""Run real V3.1 DistilBERT+Task-Head checkpoint with scripted text contracts.

Research-only. Qwen parsing is not run here. No OS interactions are possible.
"""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys

# The script resides in scripts/, while src/integration/v33/ holds the research runtime.
# Direct `python scripts/model_smoke_v33.py` puts only scripts/ on sys.path.
# Resolve the package root from this file, independent of the current working directory.
_PACKAGE_ROOT = Path(__file__).resolve().parents[1]
if str(_PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(_PACKAGE_ROOT))
from types import SimpleNamespace

from src.integration.v33 import DualHeadResearchScorer, VirtualInventory, ResearchPipelineV33
from src.integration.v33.dual_head import registry_id

BASE_SHA='531e3fdb4d8628c4c133abec3985b3ee61a7bef147c68350f552a544df73376e'
OVERLAY_SHA='7d757eed618dd7c6cbd603b0fb16dfe33e2a9ae492f30f07ce1659eba5f8cbf0'

REGISTRY = {'workspace_version':'v33-smoke-1','entities':[
  {'entity_id':'app:notepad','entity_type':'app','name':'Notepad','aliases':['note pad'],'active':True},
  {'entity_id':'file:report','entity_type':'file','name':'report.pdf','aliases':['report dot pdf'],'active':True},
  {'entity_id':'folder:archive','entity_type':'folder','name':'Archive','aliases':['archives'],'active':True},
  {'entity_id':'folder:work','entity_type':'folder','name':'Work','aliases':[],'active':True},
]}

CASES=[
 ('OPEN_APP','Open Notepad',[('APP','Notepad')],{'app_id':'app:notepad'}),
 ('COPY_FILE','Copy report dot pdf to Archive',[('SOURCE','report dot pdf'),('DESTINATION','Archive')],
  {'source_id':'file:report','destination_id':'folder:archive'}),
 ('MOVE_FILE','Move report dot pdf to Work',[('SOURCE','report dot pdf'),('DESTINATION','Work')],
  {'source_id':'file:report','destination_id':'folder:work'}),
 ('CREATE_FOLDER','Create a folder named sprint in Work',[('NEW_NAME','sprint'),('DESTINATION','Work')],
  {'new_name':'sprint','destination_id':'folder:work'}),
 ('RENAME_FILE','Rename report dot pdf to revised dot pdf',[('SOURCE','report dot pdf'),('NEW_NAME','revised dot pdf')],
  {'source_id':'file:report','new_name':'revised.pdf'}),
]

def build_contract(k, row, registry):
    intent, text, slots, arguments=row
    request_id='v33-smoke-'+str(k)
    allargs={'app_id':None,'source_id':None,'destination_id':None,'new_name':None,'query':None}
    allargs.update(arguments)
    p={'schema_version':'0.1','request_id':request_id,'workspace_version':registry.workspace_version,
       'intent':intent,'arguments':allargs,'resolution_status':'complete','missing_fields':[],'ambiguities':[]}
    spans=[];cursor=0
    lookup=[]
    for slot_type, mention in slots:
        start=text.index(mention,cursor);end=start+len(mention);cursor=end
        spans.append({'slot_type':slot_type,'start':start,'end':end,'value':mention,'confidence':None})
        f={'APP':'app_id','SOURCE':'source_id','DESTINATION':'destination_id'}.get(slot_type)
        if f:
            lookup.append({'field':f,'mention':mention,'method':'exact',
                           'resolver_status':'unique_exact','candidate_ids':[allargs[f]]})
    asr={'schema_version':'0.1','request_id':request_id,'recognized_text':text,'status':'ok',
         'asr_producer':'scripted-text-fixture-not-real-asr','audio_duration_s':0.}
    parse={'schema_version':'0.1','request_id':request_id,'recognized_text':text,'intent':intent,
           'intent_probabilities':{},'slot_spans':spans,'parser_producer':'scripted-fixture-not-qwen','status':'ok'}
    ev={'resolver_method':'lexical','entity_lookups':lookup,
        'feature_aggregation':{'entity_top_score':None,'entity_margin':None,'largest_candidate_count':1}}
    return asr,parse,p,ev

class FakeDryRun:
    def __init__(self, scorer, registry):
        self.verifier=scorer
        self.nlu=SimpleNamespace(resolver=SimpleNamespace(registry=registry))
        self._result=None
    def run_text(self,text,request_id):
        assert self._result['request_id']==request_id
        return self._result
    def run_asr(self,asr):
        return self._result


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--base-verifier-dir',required=True)
    p.add_argument('--v31-overlay',required=True)
    p.add_argument('--v31-calibration',required=True)
    p.add_argument('--device',default='cpu')
    p.add_argument('--output',required=True)
    a=p.parse_args()
    registry=SimpleNamespace(workspace_version=REGISTRY['workspace_version'],records=REGISTRY['entities'])
    inventory=VirtualInventory.for_test(registry.workspace_version,
                                       [r['entity_id'] for r in registry.records])
    scorer=DualHeadResearchScorer.from_release(
        checkpoint_dir=a.base_verifier_dir,overlay_path=a.v31_overlay,
        calibration_path=a.v31_calibration,registry=registry,device=a.device,
        virtual_inventory=inventory,expected_base_sha256=BASE_SHA,
        expected_overlay_sha256=OVERLAY_SHA)
    results=[]
    for idx,case in enumerate(CASES):
        asr,parse,proposal,evidence=build_contract(idx,case,registry)
        score=scorer.score(asr,parse,proposal,evidence,resolver_config_id=registry_id(registry))
        dry=FakeDryRun(scorer,registry)
        dry._result={'request_id':proposal['request_id'],'action_proposal':proposal,
             'resolver_evidence':evidence,'verifier_result':asdict(score),
             'decision':{'route':'reject','reason_code':'hard_checks_required'},
             'pipeline_status':'observed_reject','execution_authorized':False}
        wrapped=ResearchPipelineV33(dry,scorer).run_text(asr['recognized_text'],request_id=proposal['request_id'])
        r=wrapped['research_v33']
        assert score.status=='research_dual_calibrated',f'{case[0]} {score.status}'
        assert score.q_sem is not None and score.q_task is not None
        assert r['route'] in ('review','review_high_scoring')
        assert r['execution_authorized'] is False
        results.append({'intent':case[0],'status':score.status,'q_sem':score.q_sem,
                        'q_task':score.q_task,'research_route':r['route'],
                        'execution_authorized':False})
    # Explicit source absent in test inventory -> null task score, before neural model.
    asr,parse,proposal,evidence=build_contract(99,CASES[1],registry)
    limited=VirtualInventory.for_test(registry.workspace_version,['folder:archive','folder:work','app:notepad'])
    missing=DualHeadResearchScorer.from_release(
        checkpoint_dir=a.base_verifier_dir,overlay_path=a.v31_overlay,
        calibration_path=a.v31_calibration,registry=registry,device=a.device,
        virtual_inventory=limited,expected_base_sha256=BASE_SHA,
        expected_overlay_sha256=OVERLAY_SHA)
    missed=missing.score(asr,parse,proposal,evidence,resolver_config_id=registry_id(registry))
    assert missed.status=='virtual_gate_blocked' and missed.q_task is None
    results.append({'intent':'COPY_FILE_MISSING_VIRTUAL_SOURCE',
                    'status':missed.status,'q_sem':missed.q_sem,'q_task':missed.q_task,
                    'research_route':'blocked','execution_authorized':False})
    # With no virtual provider, semantic-only score still works (Task unsupported).
    original=DualHeadResearchScorer.from_release(
        checkpoint_dir=a.base_verifier_dir,overlay_path=a.v31_overlay,
        calibration_path=a.v31_calibration,registry=registry,device=a.device,
        expected_base_sha256=BASE_SHA,expected_overlay_sha256=OVERLAY_SHA)
    s=original.score(asr,parse,proposal,evidence,resolver_config_id=registry_id(registry))
    assert s.status=='research_semantic_only_missing_os_evidence' and s.q_task is None
    results.append({'intent':'COPY_FILE_NO_OS_EVIDENCE','status':s.status,
                    'q_sem':s.q_sem,'q_task':s.q_task,'research_route':'review',
                    'execution_authorized':False})
    output={'profile':'synthetic_text_only_v33_checkpoint_smoke',
       'not_live_qwen_or_os':True,'results':results,'passed':len(results),
       'model_sha256':BASE_SHA,'task_overlay_sha256':OVERLAY_SHA,
       'execution_authorized':False}
    Path(a.output).parent.mkdir(parents=True,exist_ok=True)
    Path(a.output).write_text(json.dumps(output,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
    print(json.dumps(output,indent=2,ensure_ascii=False,allow_nan=False))

if __name__=='__main__':main()
