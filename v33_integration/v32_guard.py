"""Fail-closed Verifier V3.2 observational resolver/decision adapter.

This module NEVER verifies filesystem state or authorizes OS execution.
Registry proof means 'consistent with this snapshot', not 'exists now on Windows'.
Weights and neural inference remain in the existing V3.1 research notebook.
"""
from __future__ import annotations
import hashlib
import json
import math
import re
from dataclasses import dataclass, asdict

_REQUIRED = {
    'OPEN_APP': {'app_id'}, 'CREATE_FOLDER': {'new_name','destination_id'},
    'COPY_FILE': {'source_id','destination_id'},
    'MOVE_FILE': {'source_id','destination_id'},
    'RENAME_FILE': {'source_id','new_name'},
}
_TYPES = {'app_id':'app','source_id':'file','destination_id':'folder'}
_ROLES = {'app_id':'APP','source_id':'SOURCE','destination_id':'DESTINATION'}
_MUTATIONS = {'CREATE_FOLDER','COPY_FILE','MOVE_FILE','RENAME_FILE'}

def fingerprint(proposal):
    return hashlib.sha256(json.dumps(proposal,sort_keys=True,separators=(',',':'),ensure_ascii=True).encode()).hexdigest()

def _text(s):
    return isinstance(s,str) and bool(s.strip()) and s==s.strip()

def _normalize(s):
    s=str(s).casefold().strip().replace('_',' ')
    s=re.sub(r'\s+dot\s+', '.',s)
    s=re.sub(r'\s*\.\s*','.',s)
    return re.sub(r'\s+',' ',s)

def validate_registry_proof(proposal, evidence, registry, *, expected_request_id=None,
                            expected_fingerprint=None, expected_workspace_version=None):
    """Verify unique exact resolver binding; return observational status only.

    A registry snapshot and resolver evidence are not OS preflight evidence.
    All inputs must be bound to a single request/working snapshot by the caller.
    """
    def result(state,reason):
        return {'state':state,'reason':reason,'registry_proof_only':True,
                'windows_file_existence_proven':False,'execution_authorized':False}
    if not all(isinstance(x,dict) for x in (proposal,evidence,registry)):
        return result('blocked','invalid_inputs')
    request_id=proposal.get('request_id')
    version=proposal.get('workspace_version')
    if not _text(request_id) or not _text(version) or proposal.get('schema_version')!='0.1':
        return result('blocked','invalid_proposal_identity')
    if expected_request_id is not None and request_id!=expected_request_id:
        return result('blocked','request_mismatch')
    if expected_fingerprint is not None and fingerprint(proposal)!=expected_fingerprint:
        return result('blocked','fingerprint_mismatch')
    if expected_workspace_version is not None and version!=expected_workspace_version:
        return result('blocked','stale_workspace')
    if registry.get('workspace_version')!=version:
        return result('blocked','registry_version_mismatch')
    if proposal.get('intent') not in _REQUIRED:
        return result('unsupported','intent_not_evidence_scored')
    if proposal.get('resolution_status')!='complete' or proposal.get('ambiguities') or proposal.get('missing_fields'):
        return result('blocked','unresolved_or_ambiguous')
    args=proposal.get('arguments')
    if not isinstance(args,dict) or set(args)!={'app_id','source_id','destination_id','new_name','query'}:
        return result('blocked','invalid_arguments')
    required=_REQUIRED[proposal['intent']]
    provided={k for k,v in args.items() if v is not None}
    if provided!=required or not all(_text(args[k]) for k in provided):
        return result('blocked','incomplete_action_arguments')
    entities=registry.get('entities')
    if not isinstance(entities,list):
        return result('blocked','invalid_registry')
    lookup_rows=evidence.get('entity_lookups')
    if not isinstance(lookup_rows,list):
        return result('blocked','missing_resolver_lookups')
    used=set()
    for field in sorted(provided & _TYPES.keys()):
        entity_id=args[field]
        found=[e for e in entities if isinstance(e,dict) and e.get('entity_id')==entity_id and e.get('active',True)]
        if len(found)!=1 or found[0].get('entity_type')!=_TYPES[field]:
            return result('blocked','entity_id_missing_duplicated_or_wrong_type')
        matches=[x for x in lookup_rows if isinstance(x,dict) and x.get('field')==field]
        if len(matches)!=1:
            return result('blocked','lookup_missing_or_duplicated')
        x=matches[0]
        if (x.get('method')!='exact' or x.get('resolver_status')!='unique_exact'
                or x.get('candidate_ids')!=[entity_id] or not _text(x.get('mention'))):
            return result('blocked','lookup_not_uniquely_exact')
        # Verify the spoken mention against an alias of the matching entity.
        alias_values=[found[0].get('name',''),*(found[0].get('aliases') or [])]
        if _normalize(x['mention']) not in {_normalize(s) for s in alias_values if _text(s)}:
            return result('blocked','lookup_mention_not_registry_alias')
        used.add(field)
    if len(lookup_rows)!=len(used):
        return result('blocked','extra_or_unbound_lookup')
    return result('registry_verified','snapshot_matches_exact_aliases')

def observe_dual_score(proposal,evidence,registry,*,q_sem=None,q_task=None,
                       policy=None,request_id=None,proposal_fingerprint=None,
                       workspace_version=None):
    """Research-only decision: never upgrades synthetic confidence to an OS permit."""
    proof=validate_registry_proof(proposal,evidence,registry,
            expected_request_id=request_id,
            expected_fingerprint=proposal_fingerprint,
            expected_workspace_version=workspace_version)
    def valid_probability(x):
        return type(x) in (float,int) and math.isfinite(x) and 0<=x<=1
    have_scores=valid_probability(q_sem) and valid_probability(q_task)
    if proof['state']=='blocked':
        route='blocked'
    elif proof['state']=='unsupported':
        route='unsupported'
    elif not have_scores:
        route='review_missing_scores'
    else:
        # Even a very high q_task does NOT prove a file exists in Windows.
        # No promoted policy is available after the V3.1 cross-split audit.
        route='review_high_scoring' if q_sem>=.7 and q_task>=.7 else 'review'
    return {'route':route,'q_sem':float(q_sem) if valid_probability(q_sem) else None,
            'q_task':float(q_task) if valid_probability(q_task) else None,
            'resolver_proof':proof,'synthetic_profile_only':True,
            'policy_promoted':False,'execution_authorized':False}
