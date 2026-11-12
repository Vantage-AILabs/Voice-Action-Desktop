#!/usr/bin/env python3
"""Audits the synthetic export; does not run models, write files, or authorize actions."""
import hashlib
import json
from collections import Counter
from pathlib import Path

root=Path(__file__).resolve().parent
manifest=json.loads((root/'manifest.json').read_text(encoding='utf-8'))

def load(name):
    data=(root/name).read_bytes()
    expected=manifest['artifacts'][name]
    assert len(data)==expected['bytes'], f'{name}: byte count mismatch'
    assert hashlib.sha256(data).hexdigest()==expected['sha256'], f'{name}: SHA256 mismatch'
    return [json.loads(s) for s in data.decode('utf-8').splitlines() if s.strip()]

goals=load('original_goals.jsonl')
pairs=load('semantic_pairs.jsonl')
dialogues=load('dialogue_cases.jsonl')
assert len(goals)==1520 and len(pairs)==6080 and len(dialogues)==360
assert len({r['record_id'] for r in goals})==len(goals)
assert len({r['request_id'] for r in goals})==len(goals)
assert len({r['pair_id'] for r in pairs})==len(pairs)
assert len({r['request_id'] for r in pairs})==len(pairs)
assert Counter(r['y_sem'] for r in pairs)=={0:3040,1:3040}
assert all(r['y_task'] is None and not r['y_task_valid'] for r in pairs)
assert all(r['q_sem'] is None and r['semantic_logit'] is None for r in pairs)
assert all(r['task_logit'] is None and r['q_task'] is None for r in pairs)
assert all(r['calibration_deployment_eligible'] is False for r in pairs)
assert all(r['audio_path'] is None and r['observed_asr_text'] is None for r in goals)
assert all(r['expected_route'] in ('choose','clarify') for r in dialogues)
assert all(r['non_executing_fixture'] for r in dialogues)
all_goals={r['record_id']:r for r in goals}
all_families={r['family_id']:r['split'] for r in goals}
assert len(all_families)==len(goals)
for pair in pairs:
    goal=all_goals[pair['record_id']]
    assert pair['family_id']==goal['family_id']
    assert pair['split']==goal['split']
    assert pair['source_request_id']==goal['request_id']
    assert pair['text'] in goal['reference_text_variants']
    gold=goal['offline_original_goal']
    matches=(pair['candidate_intent']==gold['intent'] and pair['candidate_slots']==gold['slots'])
    assert matches is bool(pair['y_sem']), pair['pair_id']
    if pair['y_sem']:
        assert all(slot['value'] in pair['text'] for slot in pair['candidate_slots'])
for name,c in manifest['splits'].items():
    assert sum(x['split']==name for x in goals)==c['original_scenarios']
    assert sum(x['split']==name for x in pairs)==c['semantic_pairs']
    assert sum(x['split']==name for x in dialogues)==c['dialogue_cases']
for info in manifest['overlap_audit'].values():
    assert info=={'shared_family_ids':0,'shared_normalized_reference_texts':0}
print('PASS: 1,520 goals, 6,080 labeled synthetic pairs, 360 dialogue fixtures.')
print('PASS: family/text split audits, reference alignments, labels, null task/model scores, SHA256.')
print('NOTE: this is NOT evidence of calibrated real-world confidence.')
