import copy
import math
import unittest
from dataclasses import asdict, dataclass
from types import SimpleNamespace
from unittest.mock import patch

import torch

from src.integration.v33 import DualHeadResearchScorer, VirtualInventory, ResearchPipelineV33
from src.integration.v33.dual_head import registry_id, pack_features
from src.integration.v33.v32_guard import fingerprint

BASE = '531e3fdb4d8628c4c133abec3985b3ee61a7bef147c68350f552a544df73376e'
OVERLAY = '7d757eed618dd7c6cbd603b0fb16dfe33e2a9ae492f30f07ce1659eba5f8cbf0'
CAL = {'deployment_validated':False, 'base_sha256':BASE, 'task_overlay_sha256':OVERLAY,
       'fit_split':'temperature_calibration',
       'temperatures':{'semantic':1.5041799802826048,'task_conditional_on_pass':.7930908666218462}}

@dataclass
class Span:
    slot_type: str
    start: int
    end: int
    value: str
    confidence: float | None = None

class Encoded(dict):
    def to(self,device):
        return Encoded({k:v.to(device) for k,v in self.items()})

class FakeTokenizer:
    def __call__(self, text, serialization, **kwargs):
        assert serialization.startswith('Desktop proposal: ')
        assert text.strip()
        return Encoded(input_ids=torch.tensor([[101, 42, 102]]),
                       attention_mask=torch.tensor([[1,1,1]]))

class FakeModel:
    def eval(self): return self
    def __call__(self, input_ids, attention_mask, features):
        assert list(features.shape)==[1,24]
        return torch.tensor([2.0]),torch.tensor([1.8])

class FakeNLU:
    def __init__(self,registry): self.resolver=SimpleNamespace(registry=registry)

class FakeDryRun:
    def __init__(self,scorer, nlu):self.verifier=scorer;self.nlu=nlu;self.result=None
    def run_text(self,text,request_id):return copy.deepcopy(self.result)
    def run_asr(self,asr):return copy.deepcopy(self.result)

class ResearchIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.registry=SimpleNamespace(workspace_version='v1',records=[
            {'entity_id':'app:notepad','entity_type':'app','name':'Notepad','aliases':['note pad'],'active':True},
            {'entity_id':'file:report','entity_type':'file','name':'report.pdf','aliases':[],'active':True},
            {'entity_id':'folder:archive','entity_type':'folder','name':'Archive','aliases':[],'active':True},
        ])
        self.inventory=VirtualInventory.for_test('v1',['app:notepad','file:report','folder:archive'])
        self.scorer=self.new_scorer(self.inventory)

    def new_scorer(self,inventory=None,cal=None,registry=None):
        return DualHeadResearchScorer(registry=registry or self.registry, model=FakeModel(),
          tokenizer=FakeTokenizer(),calibration=cal or CAL,base_sha256=BASE,overlay_sha256=OVERLAY,
          virtual_inventory=inventory)

    def case(self,intent='OPEN_APP',text='Open Notepad',slots=None,arguments=None):
        if slots is None:
            slots=[('APP','Notepad')]
        spans=[];at=0
        for role,name in slots:
            start=text.index(name,at);end=start+len(name);at=end
            spans.append(Span(role,start,end,name))
        args={'app_id':None,'source_id':None,'destination_id':None,'new_name':None,'query':None}
        args.update(arguments or {'app_id':'app:notepad'})
        p={'schema_version':'0.1','request_id':'r-1','workspace_version':'v1','intent':intent,
           'arguments':args,'resolution_status':'complete','ambiguities':[],'missing_fields':[]}
        ev={'entity_lookups':[],'feature_aggregation':{
           'entity_top_score':1.0,'entity_margin':.8,'largest_candidate_count':1}}
        for field,role in [('app_id','APP'),('source_id','SOURCE'),('destination_id','DESTINATION')]:
            if args.get(field) is not None:
                mentions=[s.value for s in spans if s.slot_type==role]
                if mentions:
                    ev['entity_lookups'].append({'field':field,'mention':mentions[0],
                           'method':'exact','resolver_status':'unique_exact','candidate_ids':[args[field]]})
        asr=SimpleNamespace(schema_version='0.1',request_id='r-1',recognized_text=text,status='ok',
                            asr_producer='text-fixture',avg_logprob=None,no_speech_prob=None,
                            critical_word_confidence=None)
        parse=SimpleNamespace(schema_version='0.1',request_id='r-1',recognized_text=text,intent=intent,
                              status='ok',parser_producer='fake-nlu',intent_probabilities={},slot_spans=spans)
        return asr,parse,p,ev

    def test_open_app_dual_output_only_virtual(self):
        a,n,p,e=self.case()
        result=self.scorer.score(a,n,p,e,resolver_config_id=registry_id(self.registry))
        self.assertEqual(result.status,'research_dual_calibrated')
        self.assertGreater(result.q_sem,.5);self.assertGreater(result.q_task,.5)
        self.assertFalse(result.task_head_validated)

    def test_no_virtual_inventory_semantic_only(self):
        a,n,p,e=self.case()
        result=self.new_scorer().score(a,n,p,e,resolver_config_id=registry_id(self.registry))
        self.assertEqual(result.status,'research_semantic_only_missing_os_evidence')
        self.assertIsNotNone(result.q_sem);self.assertIsNone(result.q_task)

    def test_virtual_missing_entity_fail_closed(self):
        a,n,p,e=self.case()
        poor=VirtualInventory.for_test('v1',[])
        result=self.new_scorer(poor).score(a,n,p,e,resolver_config_id=registry_id(self.registry))
        self.assertEqual(result.status,'virtual_gate_blocked');self.assertIsNone(result.q_task)

    def test_mismatched_fingerprint_stale_version_and_spoofed_lookup(self):
        a,n,p,e=self.case()
        bad=copy.deepcopy(p);bad['workspace_version']='old'
        res=self.scorer.score(a,n,bad,e,resolver_config_id=registry_id(self.registry))
        self.assertEqual(res.status,'evidence_blocked')
        bad=copy.deepcopy(e);bad['entity_lookups'][0]['candidate_ids']=['other']
        res=self.scorer.score(a,n,p,bad,resolver_config_id=registry_id(self.registry))
        self.assertEqual(res.status,'evidence_blocked')
        res=self.scorer.score(a,n,p,e,resolver_config_id='er-v1:spoofed')
        self.assertEqual(res.status,'identity_or_producer_mismatch')

    def test_copy_file_with_correct_spans_and_complete_evidence(self):
        a,n,p,e=self.case('COPY_FILE','Copy report.pdf to Archive',
           slots=[('SOURCE','report.pdf'),('DESTINATION','Archive')],
           arguments={'source_id':'file:report','destination_id':'folder:archive'})
        res=self.scorer.score(a,n,p,e,resolver_config_id=registry_id(self.registry))
        self.assertEqual(res.status,'research_dual_calibrated')
        self.assertFalse(res.missing_mask[9]);self.assertFalse(res.missing_mask[10])

    def test_missing_slot_and_parser_status_invalid(self):
        a,n,p,e=self.case()
        n.slot_spans=[]
        r=self.scorer.score(a,n,p,e,resolver_config_id=registry_id(self.registry))
        self.assertEqual(r.status,'span_count_mismatch')
        n.status='slot_alignment_ambiguous'
        r=self.scorer.score(a,n,p,e,resolver_config_id=registry_id(self.registry))
        self.assertEqual(r.status,'identity_or_producer_mismatch')

    def test_invalid_calibration_rejected(self):
        bad=dict(CAL);bad['temperatures']={'semantic':0,'task_conditional_on_pass':.5}
        with self.assertRaises(ValueError):self.new_scorer(cal=bad)
        bad=dict(CAL);bad['base_sha256']='wrong'
        with self.assertRaises(ValueError):self.new_scorer(cal=bad)

    def test_no_execution_and_route_review_high(self):
        a,n,p,e=self.case()
        result=self.scorer.score(a,n,p,e,resolver_config_id=registry_id(self.registry))
        dry=FakeDryRun(self.scorer,FakeNLU(self.registry))
        dry.result={'request_id':'r-1','action_proposal':p,'resolver_evidence':e,
                    'verifier_result':asdict(result),'decision':{'route':'reject'},
                    'pipeline_status':'observed_reject','execution_authorized':False}
        pipe=ResearchPipelineV33(dry,self.scorer)
        with (patch('os.system',side_effect=AssertionError('OS called')),
              patch('subprocess.run',side_effect=AssertionError('subprocess called'))):
            out=pipe.run_text('Open Notepad',request_id='r-1')
        self.assertEqual(out['research_v33']['route'],'review_high_scoring')
        self.assertFalse(out['execution_authorized'])
        self.assertEqual(out['decision']['route'],'reject')

    def test_pipeline_spoofed_output_blocked(self):
        a,n,p,e=self.case()
        result=self.scorer.score(a,n,p,e,resolver_config_id=registry_id(self.registry))
        dry=FakeDryRun(self.scorer,FakeNLU(self.registry))
        dry.result={'request_id':'r-1','action_proposal':p,'resolver_evidence':e,
                    'verifier_result':{**asdict(result),'proposal_fingerprint':'evil'},
                    'decision':{'route':'reject'},'execution_authorized':False}
        out=ResearchPipelineV33(dry,self.scorer).run_text('Open Notepad',request_id='r-1')
        self.assertEqual(out['research_v33']['reason_code'],'verifier_binding_mismatch')

    def test_malicious_prob_and_score_null_fail_closed(self):
        a,n,p,e=self.case()
        result=asdict(self.scorer.score(a,n,p,e,resolver_config_id=registry_id(self.registry)))
        dry=FakeDryRun(self.scorer,FakeNLU(self.registry))
        dry.result={'request_id':'r-1','action_proposal':p,'resolver_evidence':e,
                    'verifier_result':{**result,'q_task':float('nan')},
                    'decision':{'route':'reject'},'execution_authorized':False}
        out=ResearchPipelineV33(dry,self.scorer).run_text('Open Notepad',request_id='r-1')
        self.assertEqual(out['research_v33']['reason_code'],'task_evidence_unavailable')
        self.assertFalse(out['research_v33']['execution_authorized'])

    def test_feature_pack_malformed(self):
        with self.assertRaises(ValueError):pack_features({'confidence_invented':.99})
        with self.assertRaises(ValueError):pack_features({'source_exists':float('nan')})

if __name__=='__main__':unittest.main()
