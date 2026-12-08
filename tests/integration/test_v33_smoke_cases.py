"""Contract coverage for every actionable fixture; neural model is a test double."""
import unittest
from types import SimpleNamespace
import torch

from scripts.model_smoke_v33 import REGISTRY, CASES, build_contract, BASE_SHA, OVERLAY_SHA
from src.integration.v33 import DualHeadResearchScorer, VirtualInventory
from src.integration.v33.dual_head import registry_id

CAL={'deployment_validated':False,'base_sha256':BASE_SHA,'task_overlay_sha256':OVERLAY_SHA,
     'fit_split':'temperature_calibration',
     'temperatures':{'semantic':1.5041799802826048,'task_conditional_on_pass':.7930908666218462}}

class Encoder(dict):
    def to(self,device):return self
class Tokenizer:
    def __call__(self,a,b,**kwargs):
        return Encoder(input_ids=torch.tensor([[1,2,3]]),attention_mask=torch.tensor([[1,1,1]]))
class Model:
    def eval(self):return self
    def __call__(self,input_ids,attention_mask,features):
        return torch.tensor([1.0]),torch.tensor([2.0])

class SmokeCases(unittest.TestCase):
    def setUp(self):
        self.reg=SimpleNamespace(workspace_version=REGISTRY['workspace_version'],records=REGISTRY['entities'])
        inv=VirtualInventory.for_test(self.reg.workspace_version,[r['entity_id'] for r in self.reg.records])
        self.scorer=DualHeadResearchScorer(registry=self.reg,model=Model(),tokenizer=Tokenizer(),
            calibration=CAL,base_sha256=BASE_SHA,overlay_sha256=OVERLAY_SHA,virtual_inventory=inv)

    def test_five_supported_intents_produce_research_dual_scores(self):
        for k,row in enumerate(CASES):
            with self.subTest(intent=row[0]):
                a,n,p,e=build_contract(k,row,self.reg)
                r=self.scorer.score(a,n,p,e,resolver_config_id=registry_id(self.reg))
                self.assertEqual(r.status,'research_dual_calibrated')
                self.assertIsNotNone(r.q_task)
                self.assertFalse(r.task_head_validated)

    def test_unsupported_find_file_fail_closed(self):
        a,n,p,e=build_contract(2,CASES[1],self.reg)
        p['intent']='FIND_FILE'
        n['intent']='FIND_FILE'
        r=self.scorer.score(a,n,p,e,resolver_config_id=registry_id(self.reg))
        self.assertEqual(r.status,'evidence_unsupported')
        self.assertIsNone(r.q_task)

    def test_missing_create_folder_destination_fail_closed(self):
        row=('CREATE_FOLDER','Create a folder named sprint',[('NEW_NAME','sprint')],{'new_name':'sprint'})
        a,n,p,e=build_contract(4,row,self.reg)
        r=self.scorer.score(a,n,p,e,resolver_config_id=registry_id(self.reg))
        self.assertEqual(r.status,'evidence_blocked')
        self.assertIsNone(r.q_task)

if __name__=='__main__':unittest.main()
