"""T36-B portable helper. Requires transformers==4.51.3, torch, numpy."""
from pathlib import Path
import torch
import numpy as np
from torch import nn
from transformers import AutoTokenizer, DistilBertModel, DistilBertConfig
INTENTS = ['OPEN_APP','FIND_FILE','CREATE_FOLDER','COPY_FILE','MOVE_FILE','RENAME_FILE','NO_ACTION','OOS']
BIO_TAGS = ['O','B-APP','I-APP','B-SOURCE','I-SOURCE','B-DESTINATION','I-DESTINATION','B-NEW_NAME','I-NEW_NAME','B-QUERY','I-QUERY']
bio_to_id = {t:i for i,t in enumerate(BIO_TAGS)}
ROLE_SCHEMA = {'OPEN_APP':{'APP'},'FIND_FILE':{'QUERY'},'CREATE_FOLDER':{'NEW_NAME','DESTINATION'},'COPY_FILE':{'SOURCE','DESTINATION'},'MOVE_FILE':{'SOURCE','DESTINATION'},'RENAME_FILE':{'SOURCE','NEW_NAME'},'NO_ACTION':set(),'OOS':set()}
NON_ACTION = {'NO_ACTION','OOS'}
from torch import nn
class JointBIO(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder
        self.intent_head = nn.Linear(encoder.config.dim, 8)
        self.bio_head = nn.Linear(encoder.config.dim, 11)
    def forward(self, batch):
        d = next(self.parameters()).device
        h = self.encoder(input_ids=batch['input_ids'].to(d), attention_mask=batch['attention_mask'].to(d)).last_hidden_state
        return self.intent_head(h[:, 0]), self.bio_head(h), h

def make_nonoverlap(spans):
    chosen=[]
    for role,a,b,c in sorted(spans,key=lambda s:s[3],reverse=True):
        if not any(max(a,aa)<min(b,bb) for _,aa,bb,_ in chosen):chosen.append((role,a,b,c))
    return sorted([(r,int(a),int(b)) for r,a,b,_ in chosen],key=lambda x:(x[1],x[2],x[0]))
def wordpiece_viterbi(logits, offsets, word_ids, intent):
    if intent in NON_ACTION:return []
    assert len(offsets)==len(word_ids)==len(logits),(len(offsets),len(word_ids),len(logits))
    groups=[]
    for j,w in enumerate(word_ids):
        if w is None or offsets[j][1]<=offsets[j][0]:continue
        if groups and groups[-1][0]==w:groups[-1][1].append(j)
        else:groups.append([w,[j]])
    if not groups:return []
    logp=torch.log_softmax(logits.float().cpu(),dim=-1).numpy()
    K=len(BIO_TAGS)
    scores=np.full((len(groups),K),-1e6,dtype=np.float64)
    allowed=ROLE_SCHEMA[intent]
    for gi,(_,indices) in enumerate(groups):
        scores[gi,bio_to_id['O']]=float(logp[indices,bio_to_id['O']].sum())
        for role in allowed:
            b=bio_to_id['B-'+role];i=bio_to_id['I-'+role]
            scores[gi,b]=float(logp[indices[0],b] + logp[indices[1:],i].sum())
            scores[gi,i]=float(logp[indices,i].sum())
    transitions=np.full((K,K),-1e6,dtype=np.float64)
    # O and B can follow everything; I can follow only same-role B or I.
    for prev in range(K):
        transitions[prev,bio_to_id['O']]=0
        for role in allowed:
            transitions[prev,bio_to_id['B-'+role]]=0
            if prev in (bio_to_id['B-'+role],bio_to_id['I-'+role]):
                transitions[prev,bio_to_id['I-'+role]]=0
    dp=np.full(K,-1e12,dtype=np.float64)
    dp[bio_to_id['O']]=0
    back=[]
    for j in range(len(groups)):
        candidates=dp[:,None]+transitions
        predecessor=candidates.argmax(axis=0)
        dp=candidates[predecessor,np.arange(K)]+scores[j]
        back.append(predecessor)
    path=[0]*len(groups)
    tag=int(dp.argmax())
    for j in range(len(groups)-1,-1,-1):
        path[j]=tag
        tag=int(back[j][tag])
    spans=[];active=None
    def flush():
        nonlocal active
        if active is not None:
            role,begin,end,conf=active
            spans.append((role,begin,end,float(sum(conf)/len(conf))))
            active=None
    for (_,indices),tid in zip(groups,path):
        tag=BIO_TAGS[tid]
        a=offsets[indices[0]][0];b=offsets[indices[-1]][1]
        if tag=='O':flush();continue
        prefix,role=tag.split('-',1)
        c=float(np.exp(logp[indices[0],tid])) if prefix=='B' else float(np.exp(logp[indices[0],tid]))
        if prefix=='B' or active is None or active[0]!=role:
            flush();active=(role,a,b,[c])
        else:
            active=(role,active[1],b,active[3]+[c])
    flush()
    best={}
    for role,a,b,conf in spans:
        if role not in ROLE_SCHEMA[intent]:continue
        if role not in best or conf>best[role][-1]:best[role]=(role,a,b,conf)
    return make_nonoverlap(list(best.values()))


@torch.inference_mode()
def load_release(root, device='cpu'):
    root = Path(root)
    encoder = DistilBertModel(DistilBertConfig.from_pretrained(str(root/'model')))
    model = JointBIO(encoder)
    weights = torch.load(root/'model'/'model.pt',map_location='cpu',weights_only=True)
    model.load_state_dict(weights,strict=True)
    model = model.to(device).eval()
    tokenizer = AutoTokenizer.from_pretrained(str(root/'tokenizer'),use_fast=True)
    return model, tokenizer

@torch.inference_mode()
def predict_text(text, model, tokenizer):
    d = next(model.parameters()).device
    enc = tokenizer(text,return_offsets_mapping=True,return_tensors='pt',truncation=False)
    if enc['input_ids'].shape[1]>128:raise ValueError('Over 128 WordPieces; no silent truncation')
    batch={'input_ids':enc['input_ids'].to(d),'attention_mask':enc['attention_mask'].to(d)}
    intent_logits,bio_logits,_ = model(batch)
    intent = INTENTS[intent_logits.argmax(dim=-1).item()]
    spans = wordpiece_viterbi(bio_logits[0].cpu(),[tuple(x) for x in enc['offset_mapping'][0].tolist()],enc.word_ids(batch_index=0),intent)
    return {'intent':intent,'slots':[{'role':r,'value':text[a:b],'start':a,'end':b} for r,a,b in spans]}
