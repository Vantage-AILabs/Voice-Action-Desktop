"""ASR Project13 entity resolution runtime (demo registry / no OS execution).
Public imports: Registry, Resolver, MiniLMIndex, ranking_metrics, score_queries,
validate_new_name, normalize, make_proposal. No filesystem operation is executed.
"""
from __future__ import annotations
from collections import defaultdict
from difflib import SequenceMatcher
import hashlib
import json
import re
import sqlite3
import time
from pathlib import Path
from typing import Any
import numpy as np

from src.shared.rename_target import canonical_rename_target

try:
    from rapidfuzz.fuzz import WRatio
except ImportError:
    def WRatio(a, b):
        return 100.0 * SequenceMatcher(None, a, b).ratio()

ENTITY_TYPES = {'app', 'file', 'folder'}
INTENT_ROLES = {
    'OPEN_APP': ('APP',),
    'FIND_FILE': ('QUERY',),
    'CREATE_FOLDER': ('NEW_NAME', 'DESTINATION'),
    'COPY_FILE': ('SOURCE', 'DESTINATION'),
    'MOVE_FILE': ('SOURCE', 'DESTINATION'),
    'RENAME_FILE': ('SOURCE', 'NEW_NAME'),
    'NO_ACTION': (),
    'OOS': (),
}
REQUIRED = {
    'OPEN_APP': ('APP',),
    'FIND_FILE': ('QUERY',),
    'CREATE_FOLDER': ('NEW_NAME',),  # DESTINATION is optional in desktop NLU.
    'COPY_FILE': ('SOURCE', 'DESTINATION'),
    'MOVE_FILE': ('SOURCE', 'DESTINATION'),
    'RENAME_FILE': ('SOURCE', 'NEW_NAME'),
    'NO_ACTION': (), 'OOS': (),
}
ROLE_TO_FIELD = {'APP':'app_id', 'SOURCE':'source_id', 'DESTINATION':'destination_id',
                 'NEW_NAME':'new_name', 'QUERY':'query'}
ROLE_TO_TYPE = {'APP':'app', 'SOURCE':'file', 'DESTINATION':'folder'}
ARG_FIELDS = ('app_id', 'source_id', 'destination_id', 'new_name', 'query')
WIN_RESERVED = {'CON', 'PRN', 'AUX', 'NUL'} | {f'COM{i}' for i in range(1,10)} | {f'LPT{i}' for i in range(1,10)}


def normalize(text: str) -> str:
    s = str(text).casefold().strip().replace('_', ' ')
    s = re.sub(r'\s+dot\s+', '.', s)
    s = re.sub(r'\s*\.\s*', '.', s)
    return re.sub(r'\s+', ' ', s)


def validate_new_name(name: str) -> bool:
    if not isinstance(name, str) or not name or name != name.strip():
        return False
    if name in ('.', '..') or name.endswith(('.', ' ')) or len(name) > 255:
        return False
    if any(ord(ch) < 32 or ch in '<>:"/\\|?*' for ch in name):
        return False
    return name.split('.')[0].upper() not in WIN_RESERVED


class Registry:
    def __init__(self, records: list[dict], workspace_version: str):
        self.workspace_version = str(workspace_version)
        if not self.workspace_version:
            raise ValueError('workspace_version is required')
        self.records = []
        self.by_id = {}
        self.alias_index = defaultdict(list)
        self.alias_rows = []
        for r in records:
            d = dict(r)
            if d.get('entity_type') not in ENTITY_TYPES:
                raise ValueError('Invalid entity_type')
            entity_id = str(d.get('entity_id') or '')
            if not entity_id or entity_id in self.by_id:
                raise ValueError('Missing/duplicate entity_id')
            if not isinstance(d.get('name'), str) or not d['name'].strip():
                raise ValueError('Missing entity name')
            if not isinstance(d.get('aliases', []), list):
                raise ValueError('aliases must be list')
            if not d.get('active', True):
                continue
            d['entity_id'] = entity_id
            d['aliases'] = list(d.get('aliases', []))
            self.records.append(d)
            self.by_id[entity_id] = d
            unique_aliases = sorted(set(normalize(a) for a in [d['name'], *d['aliases']] if str(a).strip()))
            for a in unique_aliases:
                self.alias_index[(d['entity_type'], a)].append(entity_id)
                self.alias_rows.append({'entity_id': entity_id, 'entity_type': d['entity_type'], 'alias': a})
        for value in self.alias_index.values():
            value.sort()
        self.alias_rows.sort(key=lambda r:(r['entity_type'], r['entity_id'], r['alias']))
        if not self.records:
            raise ValueError('Empty active registry')

    @classmethod
    def load_json(cls, path):
        data = json.loads(Path(path).read_text(encoding='utf-8'))
        return cls(data['entities'], data['workspace_version'])

    def exact_ids(self, query, entity_type):
        return list(self.alias_index.get((entity_type, normalize(query)), []))

    def export_sqlite(self, path):
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        con = sqlite3.connect(str(p))
        with con:
            con.execute('DROP TABLE IF EXISTS aliases')
            con.execute('DROP TABLE IF EXISTS entities')
            con.execute('CREATE TABLE entities(entity_id TEXT PRIMARY KEY, entity_type TEXT NOT NULL, name TEXT NOT NULL, canonical_location TEXT, active INTEGER NOT NULL)')
            con.execute('CREATE TABLE aliases(entity_id TEXT NOT NULL, alias TEXT NOT NULL, FOREIGN KEY(entity_id) REFERENCES entities(entity_id))')
            for r in self.records:
                con.execute('INSERT INTO entities VALUES (?, ?, ?, ?, ?)', (r['entity_id'], r['entity_type'], r['name'], r.get('canonical_location',''), 1))
            for r in self.alias_rows:
                con.execute('INSERT INTO aliases VALUES (?, ?)', (r['entity_id'], r['alias']))
            con.execute('CREATE INDEX aliases_type_idx ON aliases(alias)')
            con.execute('PRAGMA user_version=1')
        con.close()


class MiniLMIndex:
    def __init__(self, registry: Registry, model_name='sentence-transformers/all-MiniLM-L6-v2', device='cpu'):
        from sentence_transformers import SentenceTransformer
        self.registry = registry
        self.model_name = model_name
        self.model = SentenceTransformer(model_name, device=device)
        self.alias_rows = registry.alias_rows
        self.vectors = np.asarray(self.model.encode([r['alias'] for r in self.alias_rows],
                                        batch_size=64, normalize_embeddings=True,
                                        convert_to_numpy=True, show_progress_bar=False), dtype=np.float32)
        if self.vectors.shape[0] != len(self.alias_rows):
            raise AssertionError('Embedding shape mismatch')

    @classmethod
    def load_npz(cls, registry: Registry, path, model_name='sentence-transformers/all-MiniLM-L6-v2', device='cpu'):
        from sentence_transformers import SentenceTransformer
        obj = cls.__new__(cls)
        obj.registry = registry
        obj.model_name = model_name
        obj.model = SentenceTransformer(model_name, device=device)
        obj.alias_rows = registry.alias_rows
        with np.load(path, allow_pickle=False) as idx:
            row_ids = idx['entity_ids'].tolist()
            row_types = idx['entity_types'].tolist()
            row_aliases = idx['aliases'].tolist()
            obj.vectors = np.asarray(idx['embeddings'], dtype=np.float32)
        expected = [(r['entity_id'], r['entity_type'], r['alias']) for r in registry.alias_rows]
        observed = list(zip(row_ids, row_types, row_aliases))
        if expected != observed or obj.vectors.shape[0] != len(expected):
            raise ValueError('Index does not match registry snapshot')
        return obj

    def scores(self, query: str, entity_type: str):
        vec = self.model.encode([normalize(query)], normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)[0]
        similarity = self.vectors @ np.asarray(vec, dtype=np.float32)
        values = {}
        for j, row in enumerate(self.alias_rows):
            if row['entity_type'] == entity_type:
                eid = row['entity_id']
                values[eid] = max(values.get(eid, -float('inf')), float(similarity[j]))
        return values

    def export_npz(self, path):
        np.savez_compressed(path, embeddings=self.vectors,
                            entity_ids=np.asarray([r['entity_id'] for r in self.alias_rows], dtype='U100'),
                            entity_types=np.asarray([r['entity_type'] for r in self.alias_rows], dtype='U16'),
                            aliases=np.asarray([r['alias'] for r in self.alias_rows], dtype='U512'))


class Resolver:
    def __init__(self, registry: Registry, mini_index: MiniLMIndex|None=None, policy: dict|None=None):
        self.registry = registry
        self.mini_index = mini_index
        # Conservative by default. Approximate acceptance must be explicitly enabled.
        self.policy = policy or {}

    def rank(self, query: str, entity_type: str, method='lexical', k=5):
        if entity_type not in ENTITY_TYPES or not isinstance(query, str):
            raise ValueError('Bad query/type')
        q = normalize(query)
        if not q:
            return []
        exact = set(self.registry.exact_ids(q, entity_type))
        if method == 'lexical':
            scores = {}
            for row in self.registry.alias_rows:
                if row['entity_type'] == entity_type:
                    eid = row['entity_id']
                    scores[eid] = max(scores.get(eid, -float('inf')), WRatio(q, row['alias'])/100.0)
        elif method == 'minilm':
            if self.mini_index is None:
                raise RuntimeError('MiniLM index not loaded')
            scores = self.mini_index.scores(q, entity_type)
        else:
            raise ValueError('method must be lexical or minilm')
        for eid in exact:
            scores[eid] = max(1.0, scores.get(eid,-float('inf')))
        ranked = sorted(scores.items(), key=lambda v: (-v[1], v[0]))
        return [{'entity_id':e, 'score':round(float(score),6), 'exact_alias': e in exact,
                 'entity_type':entity_type, 'name':self.registry.by_id[e]['name']}
                for e, score in ranked[:k]]

    def lookup(self, text, entity_type, method='lexical', *, allow_approximate=False):
        exact = self.registry.exact_ids(text, entity_type)
        top = self.rank(text, entity_type, method=method, k=5)
        top_score = top[0]['score'] if top else None
        margin = round(top[0]['score']-top[1]['score'],6) if len(top)>1 else None
        evidence = {'method':method, 'score_scale':'0..1 lexical ratio' if method=='lexical' else 'cosine similarity',
                    'top_score':top_score,'margin':margin,'candidate_count':len(top), 'top_k':top}
        if len(exact)>1:
            return ('ambiguous', None, sorted(exact), evidence)
        if len(exact)==1:
            return ('complete',exact[0],[],evidence)
        if not top:
            return ('missing_fields',None,[],evidence)
        # Approximate matching is disabled for all mutation paths in this release.
        # Optional demonstration policy is only used for OPEN_APP; not authorization.
        conf = self.policy.get(method,{})
        threshold = float(conf.get('threshold',1.01))
        min_margin = float(conf.get('margin',0.1))
        if allow_approximate and len(top)>=1 and top_score>=threshold and (margin is None or margin>=min_margin):
            return ('complete',top[0]['entity_id'],[],evidence)
        if len(top)>1 and top_score>=threshold and (margin is None or margin < min_margin):
            return ('ambiguous',None,[x['entity_id'] for x in top[:5]],evidence)
        return ('missing_fields',None,[],evidence)

    def resolve_action(self, parse_result: dict, method='lexical', *, request_id='demo-request', expected_workspace_version=None):
        r = self.registry
        proposal = {'schema_version':'0.1','request_id':str(request_id), 'workspace_version':r.workspace_version,
                    'intent':parse_result.get('intent') if isinstance(parse_result,dict) else None,
                    'arguments':dict.fromkeys(ARG_FIELDS,None), 'resolution_status':'invalid',
                    'missing_fields':[], 'ambiguities':[]}
        evidence = {'resolver_method':method, 'resolver_version':'er-v1', 'entity_evidence':{},
                    'entity_lookups': [], 'retrieval':[], 'feature_aggregation':{'entity_top_score':None,'entity_margin':None,'largest_candidate_count':0}}
        intent = proposal['intent']
        if intent not in INTENT_ROLES:
            # Fail closed, no fabricated fallback intent.
            return proposal, evidence
        if expected_workspace_version is not None and expected_workspace_version!=r.workspace_version:
            return proposal,evidence
        if intent in ('NO_ACTION','OOS'):
            if parse_result.get('slots') not in ([],None):
                return proposal,evidence
            proposal['resolution_status']='no_action' if intent=='NO_ACTION' else 'out_of_scope'
            return proposal,evidence
        slots = parse_result.get('slots')
        if not isinstance(slots,list):
            return proposal,evidence
        roles = {}
        for slot in slots:
            if not isinstance(slot,dict):
                return proposal,evidence
            role = slot.get('role',slot.get('type'))
            val = slot.get('value')
            if role not in INTENT_ROLES[intent] or not isinstance(val,str) or not val.strip():
                return proposal,evidence
            if role in roles and roles[role] != val:
                return proposal,evidence
            roles[role] = val
        if intent in ('COPY_FILE','MOVE_FILE') and roles.get('SOURCE') and roles.get('DESTINATION'):
            if normalize(roles['SOURCE'])==normalize(roles['DESTINATION']):
                # The same string is not enough to prove identity; executor checks real IDs.
                pass
        states = []
        # Resolve every supplied allowed role, even when it is optional.
        # CREATE_FOLDER may omit DESTINATION; keep destination_id=None rather
        # than inventing a filesystem target. Execution must use an explicitly
        # approved workspace default or request the destination from the user.
        for role in INTENT_ROLES[intent]:
            field = ROLE_TO_FIELD[role]
            value = roles.get(role)
            if value is None:
                if role in REQUIRED[intent]:
                    proposal['missing_fields'].append(field)
                    states.append('missing_fields')
                continue
            if role=='NEW_NAME':
                if intent == 'RENAME_FILE':
                    value = canonical_rename_target(value)
                if not validate_new_name(value):
                    return proposal,evidence
                proposal['arguments'][field] = value
            elif role=='QUERY':
                proposal['arguments'][field] = value
                evidence['retrieval'] = self.rank(value,'file',method,k=5)
            else:
                # Approximate auto-resolution for mutation targets is OFF by default.
                allow_approx = intent=='OPEN_APP' and bool(self.policy.get('allow_approximate_app',False))
                status, eid, ambiguous, ev = self.lookup(value,ROLE_TO_TYPE[role],method,allow_approximate=allow_approx)
                evidence['entity_evidence'][field] = ev
                exact_ids = [item['entity_id'] for item in ev['top_k'] if item['exact_alias']]
                if status == 'complete' and eid is not None and exact_ids == [eid]:
                    evidence['entity_lookups'].append({
                        'field': field, 'mention': value, 'method': 'exact',
                        'resolver_status': 'unique_exact', 'candidate_ids': exact_ids,
                    })
                states.append(status)
                if eid is not None:
                    proposal['arguments'][field]=eid
                if status=='ambiguous':
                    proposal['ambiguities'].append({'field':field,'candidate_ids':ambiguous})
                elif status=='missing_fields':
                    proposal['missing_fields'].append(field)
        evs = list(evidence['entity_evidence'].values())
        s = [e['top_score'] for e in evs if e['top_score'] is not None]
        m = [e['margin'] for e in evs if e['margin'] is not None]
        evidence['feature_aggregation'] = {
            'entity_top_score':min(s) if s else None,
            'entity_margin':min(m) if m else None,
            'largest_candidate_count':max([e['candidate_count'] for e in evs],default=0)}
        if proposal['ambiguities']:
            proposal['resolution_status']='ambiguous'
        elif proposal['missing_fields']:
            proposal['resolution_status']='missing_fields'
        else:
            proposal['resolution_status']='complete'
        return proposal,evidence


def ranking_metrics(resolver:Resolver, queries:list[dict], method='lexical'):
    # A query can have several relevant IDs. Empty relevance is kept out of ranking denominator.
    scores=[]; recall=[]; first=[]; lat=[]; neg=[]; wrong_auto_on_negative=0
    for q in queries:
        t0=time.perf_counter()
        ranked=resolver.rank(q['query'],q['entity_type'],method,5)
        lat.append((time.perf_counter()-t0)*1000)
        got=[x['entity_id'] for x in ranked]
        relevant=set(q['relevant_ids'])
        if relevant:
            matches=[i for i,eid in enumerate(got,1) if eid in relevant]
            scores.append(1.0/min(matches) if matches else 0.0)
            recall.append(len(relevant.intersection(got))/len(relevant))
            first.append(float(bool(got) and got[0] in relevant))
        else:
            neg.append({'query':q['query'],'top_id':got[0] if got else None})
            status,_,_,_ = resolver.lookup(q['query'],q['entity_type'],method,allow_approximate=False)
            if status=='complete': wrong_auto_on_negative += 1
    return {'all_queries':len(queries), 'positive_queries':len(scores), 'negative_queries':len(neg),
            'mrr_at_5':round(float(np.mean(scores)),6) if scores else None,
            'recall_at_5':round(float(np.mean(recall)),6) if recall else None,
            'top1_relevant_rate':round(float(np.mean(first)),6) if first else None,
            'median_rank_latency_ms':round(float(np.median(lat)),3) if lat else None,
            'negative_exact_auto_resolution_rate':round(wrong_auto_on_negative/len(neg),6) if neg else None,
            'note':'Demo registry and hand-authored fixture queries; not an independent user benchmark.'}


def tune_app_threshold(resolver:Resolver, queries:list[dict], method='lexical'):
    # Among simple app queries on DEV only, choose highest safe coverage with zero observed wrong accepts.
    # This does NOT validate real-world calibration; score isn't a probability.
    samples=[q for q in queries if q['entity_type']=='app']
    candidates=[]
    for threshold in ([.55,.65,.75,.85,.95,1.01] if method=='lexical' else [.30,.40,.50,.60,.70,.80,.90,1.01]):
        for margin in [.03,.08,.15,.25]:
            accepted=correct=wrong=0
            for q in samples:
                exact=resolver.registry.exact_ids(q['query'],'app')
                rank=resolver.rank(q['query'],'app',method,k=2)
                if len(exact)==1:
                    chosen=exact[0]
                elif len(exact)>1 or not rank:
                    chosen=None
                else:
                    delta=rank[0]['score']-rank[1]['score'] if len(rank)>1 else float('inf')
                    chosen=rank[0]['entity_id'] if rank[0]['score']>=threshold and delta>=margin else None
                if chosen:
                    accepted+=1
                    if chosen in q['relevant_ids']:
                        correct+=1
                    else:
                        wrong+=1
            if wrong==0:
                candidates.append((correct,accepted,threshold,margin))
    _,_,t,m = max(candidates, key=lambda c:(c[0],c[1],c[2],c[3])) if candidates else (0,0,1.01,.25)
    return {'threshold':t,'margin':m,'scope':'OPEN_APP only; tuned on demo dev'}

