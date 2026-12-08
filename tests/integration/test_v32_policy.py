import unittest
from src.integration.v33.v32_guard import validate_registry_proof,observe_dual_score,fingerprint
from research.verifier.v3_2.v32_policy_audit import wilson_upper

class GuardTests(unittest.TestCase):
 def setUp(self):
  self.registry={'workspace_version':'snap1','entities':[{'entity_id':'app:1','entity_type':'app','name':'Notepad','aliases':['note pad'],'active':True}]}
  self.p={'schema_version':'0.1','request_id':'req-1','workspace_version':'snap1','intent':'OPEN_APP',
    'arguments':{'app_id':'app:1','source_id':None,'destination_id':None,'new_name':None,'query':None},
    'resolution_status':'complete','missing_fields':[],'ambiguities':[]}
  self.ev={'entity_lookups':[{'field':'app_id','mention':'Notepad','method':'exact','resolver_status':'unique_exact','candidate_ids':['app:1']}]}
 def test_registry_snapshot_valid_not_os(self):
  r=validate_registry_proof(self.p,self.ev,self.registry,expected_request_id='req-1',expected_fingerprint=fingerprint(self.p))
  self.assertEqual(r['state'],'registry_verified');self.assertFalse(r['windows_file_existence_proven'])
 def test_missing_stale_wrong_type(self):
  self.assertEqual(validate_registry_proof(self.p,self.ev,{**self.registry,'workspace_version':'old'})['state'],'blocked')
  bad={**self.registry,'entities':[{**self.registry['entities'][0],'entity_type':'file'}]}
  self.assertEqual(validate_registry_proof(self.p,self.ev,bad)['state'],'blocked')
 def test_spoofed_evidence_and_missing(self):
  self.assertEqual(validate_registry_proof(self.p,{'entity_lookups':[]},self.registry)['state'],'blocked')
  forged={'entity_lookups':[{**self.ev['entity_lookups'][0],'candidate_ids':['other']} ]}
  self.assertEqual(validate_registry_proof(self.p,forged,self.registry)['state'],'blocked')
 def test_high_score_still_review_no_execution(self):
  r=observe_dual_score(self.p,self.ev,self.registry,q_sem=.999,q_task=.999)
  self.assertEqual(r['route'],'review_high_scoring');self.assertFalse(r['execution_authorized'])
 def test_invalid_probability(self):
  r=observe_dual_score(self.p,self.ev,self.registry,q_sem=1.1,q_task=.7)
  self.assertEqual(r['route'],'review_missing_scores')
 def test_confidence_bound(self):
  self.assertGreater(wilson_upper(0,178),.01)
  self.assertLess(wilson_upper(0,400),.01)

if __name__=='__main__':unittest.main()

class MoreGuardTests(GuardTests):
 def test_unsupported_search(self):
  p={**self.p,'intent':'FIND_FILE','arguments':{'app_id':None,'source_id':None,'destination_id':None,'new_name':None,'query':'report'}}
  self.assertEqual(validate_registry_proof(p,{'entity_lookups':[]},self.registry)['state'],'unsupported')
 def test_missing_destination_never_passes(self):
  p={**self.p,'intent':'CREATE_FOLDER','arguments':{'app_id':None,'source_id':None,'destination_id':None,'new_name':'new','query':None}}
  self.assertEqual(validate_registry_proof(p,{'entity_lookups':[]},self.registry)['state'],'blocked')
