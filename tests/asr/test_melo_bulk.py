import copy,hashlib,runpy,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
M=runpy.run_path(str(ROOT/'scripts/asr/generate_melo_candidate_audio.py'))
BASE=runpy.run_path(str(ROOT/'tests/asr/test_melo_review.py'))['queue']()
class MeloBulkTests(unittest.TestCase):
 def test_full_test_assignment_validation_and_rejections(self):
  rows=[]
  for i in range(2000):
   r=copy.deepcopy(BASE[i%4]);identity=f'fixture:{i}';r.update(request_id=identity,reference_text=identity,preselected_review=i<34,audio_basename=hashlib.sha256(identity.encode()).hexdigest()[:20],seed=int(hashlib.sha256(('17|'+identity).encode()).hexdigest()[:8],16)%(2**31));rows.append(r)
  M['validate_bulk'](rows)
  for key,value in [('partition','upstream_fit'),('seed',-1),('preselected_review',False),('speaker_id',4)]:
   altered=copy.deepcopy(rows);altered[0][key]=value
   with self.assertRaises((AssertionError,KeyError)):M['validate_bulk'](altered)
