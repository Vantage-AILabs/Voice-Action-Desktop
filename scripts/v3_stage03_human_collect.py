"""Stage03 Phase B: explicitly human-written, human-labeled, read-only model evidence.

Never calls execute(). Never converts model agreement or scratch success to gold.
No downloaded models, production configuration edits, or policy promotions.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import stat
import tempfile
import uuid

R2_SHA = '7332cb41790fa7baa93289855d2c35d939c5fad36f806b0096a06758da8f7732'
SCHEMA = 'v3-stage03-human-evidence-1'
INTENTS = ('OPEN_APP', 'COPY_FILE', 'MOVE_FILE', 'RENAME_FILE', 'CREATE_FOLDER', 'FIND_FILE', 'NO_ACTION', 'OOS')
R2_INTENTS = frozenset(INTENTS[:5])
SPLITS = ('temperature_calibration', 'policy_tuning', 'final_test')


def family_split(family: str) -> str:
    """Assign command families BEFORE model inference; stable across backends."""
    if not isinstance(family, str) or len(family.strip()) < 4 or len(family) > 100:
        raise ValueError('Use a stable, nonempty family ID (4..100 chars)')
    digest = hashlib.sha256(('stage03-human-family-v1:' + family).encode('utf-8')).digest()
    bucket = int.from_bytes(digest[:8], 'big') % 100
    return ('temperature_calibration' if bucket < 50 else
            'policy_tuning' if bucket < 75 else 'final_test')


def _validate_local_output(out: Path) -> Path:
    out = Path(out).absolute()
    parts = [p.lower() for p in out.parts]
    if not any(parts[i:i+4] == ['artifacts','local','v3','stage03'] for i in range(len(parts)-3)):
        raise ValueError('Evidence must stay under artifacts/local/v3/stage03/')
    return out


def _refuse_reparse(path: Path):
    for p in (path, *path.parents):
        if p.exists() or p.is_symlink():
            st = p.lstat()
            if p.is_symlink() or stat.S_ISLNK(st.st_mode) or getattr(st,'st_file_attributes',0) & 0x400:
                raise ValueError('Symlink/junction not permitted for evidence scratch')


def make_scratch() -> Path:
    """Create only harmless temporary files for READ-ONLY entity grounding."""
    root = Path(tempfile.gettempdir()) / ('v3_stage03_' + uuid.uuid4().hex[:12])
    _refuse_reparse(root)
    root.mkdir(mode=0o700)
    for item in ('Inbox', 'Archive', 'Reports'):
        (root / item).mkdir()
    for filename in ('notes.txt', 'report.txt', 'draft.txt', 'meeting.txt'):
        (root / filename).write_text('Stage03 disposable read-only fixture\n',encoding='utf-8')
    return root


def validate_scratch(root: Path) -> Path:
    root = Path(root).absolute()
    _refuse_reparse(root)
    if not root.is_dir() or not root.name.startswith('v3_stage03_'):
        raise ValueError('Use an existing v3_stage03_* scratch folder')
    if not root.resolve().is_relative_to(Path(tempfile.gettempdir()).resolve()):
        raise ValueError('Scratch must be inside the current user TEMP')
    return root


def _read_rows(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open(encoding='utf-8') as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _fingerprint(text: str) -> str:
    return hashlib.sha256(' '.join(text.split()).casefold().encode('utf-8')).hexdigest()


def check_existing(out: Path, *, family: str, text: str, backend: str) -> None:
    """Refuse duplicated cases and cross-family copies, including cross-split leakage."""
    current = _fingerprint(text)
    for split in SPLITS:
        for old in _read_rows(out / (split + '.jsonl')):
            if old.get('family_id') == family and split != family_split(family):
                raise ValueError('Family ID already assigned to a different split')
            if old.get('goal_sha256') == current:
                if old.get('family_id') != family:
                    raise ValueError('Identical goal across different families: potential leakage')
                if old.get('backend') == backend:
                    raise ValueError('Goal already recorded with this backend')


def record_evidence(*, out: Path, family: str, text: str, expected_intent: str,
                    backend: str, observed: dict, human_label: bool,
                    human_attested: bool, model_id: str) -> dict:
    """Only human labels become semantic gold; no task gold is synthesized."""
    if not human_attested:
        raise ValueError('Explicit human authorship/review is required')
    if expected_intent not in INTENTS or backend not in ('qwen','t36'):
        raise ValueError('Invalid expected intent or backend')
    if not text.strip() or len(text) > 500:
        raise ValueError('Provide an actual user-written command (1..500 characters)')
    if model_id != 'sha256:' + R2_SHA:
        raise ValueError('Wrong verifier checkpoint: R2 SHA lock did not match')
    out = _validate_local_output(out)
    _refuse_reparse(out)
    check_existing(out,family=family,text=text,backend=backend)
    proposal = observed.get('action_proposal') or {}
    verifier = observed.get('verifier_result') or {}
    predicted_intent = proposal.get('intent')
    if predicted_intent not in INTENTS:
        raise ValueError('No contract-valid model intent; save to unscored diagnostics instead')
    if human_label and predicted_intent != expected_intent:
        raise ValueError('A mismatched predicted intent cannot be labeled semantic success')
    q_sem = verifier.get('q_sem') if predicted_intent in R2_INTENTS else None
    q_task = verifier.get('q_task') if predicted_intent in R2_INTENTS else None
    for name,p in [('q_sem',q_sem),('q_task',q_task)]:
        if p is not None and (type(p) not in (int,float) or not 0 <= p <= 1):
            raise ValueError('Invalid neural probability '+name)
    # The original human goal is saved only in a gitignored local artifact.
    row = {
        'schema':SCHEMA,'case_id':'s03-'+uuid.uuid4().hex,'family_id':family,
        'original_goal_provenance':'human_written',
        'original_goal_human_reviewed':True,'domain':'real_user_text',
        'goal_text':text,'goal_sha256':_fingerprint(text),
        'expected_intent_human':expected_intent, 'intent':predicted_intent,
        'backend':backend,'q_sem':q_sem,'y_sem':human_label,
        'q_task':q_task,'y_task':None,'windows_postcondition_verified':False,
        'verifier_model_id':model_id,
        'verifier_calibration_id':verifier.get('calibration_id'),
        'verifier_status':verifier.get('status'),
        'created_utc':datetime.now(timezone.utc).isoformat(),
        'execution_status':'not_executed',
    }
    out.mkdir(parents=True,exist_ok=True)
    with (out/(family_split(family)+'.jsonl')).open('a',encoding='utf-8') as stream:
        stream.write(json.dumps(row,ensure_ascii=False,sort_keys=True)+'\n')
    return {k:row[k] for k in ('case_id','family_id','intent','expected_intent_human','backend','q_sem','q_task','y_sem','y_task')}


def infer_read_only(*, text: str, backend: str, scratch: Path, config_file: Path | None = None):
    from src.desktop_app.gui import config_path
    from src.desktop_app.models import Models
    from src.desktop_app.service import DesktopService
    cfg = json.loads((config_file or config_path()).read_text(encoding='utf-8'))
    spec = cfg.get('models') or {}
    key = 'qwen' if backend == 'qwen' else 'distilbert'
    models = Models()
    try:
        models.load(key,spec[key]); models.load('verifier',spec['verifier'])
        model_id = getattr(models.loaded['verifier'],'model_id',None)
        if model_id != 'sha256:' + R2_SHA:
            raise ValueError('R2 checkpoint SHA mismatch before inference')
        restricted = {'roots':[str(validate_scratch(scratch))],
                      'apps':cfg['apps'],'nlu_mode':('qwen_only' if backend=='qwen' else 'distilbert_only')}
        service = DesktopService(models,restricted)
        try:
            response = service.prepare(text=text)
            # IMPORTANT: no execute() call, no token/phrase ever persisted.
            return response['observation'], model_id
        finally:
            service.cancel()
    finally:
        models.unload()


def collect_cli(args):
    split = family_split(args.family)
    scratch = validate_scratch(args.scratch)
    print('Frozen family split:',split,'| backend:',args.backend)
    print('Only your genuine human-authored commands count; no template copying or auto-labeling.')
    text = input('Enter a command YOU wrote for the original goal: ').strip()
    if not text:
        print('No input; nothing saved');return
    if input('Confirm YOU authored this and expected '+args.intent+' [type YES]: ').strip() != 'YES':
        print('Not attested; nothing saved');return
    check_existing(_validate_local_output(args.out),family=args.family,text=text,backend=args.backend)
    observed,model_id = infer_read_only(text=text,backend=args.backend,scratch=scratch,config_file=args.config_file)
    proposal = observed.get('action_proposal') or {}
    parse = observed.get('parse_result') or {}
    verifier = observed.get('verifier_result') or {}
    print('\nObserved model intent:',proposal.get('intent'))
    print('Resolution status:',proposal.get('resolution_status'))
    print('Extracted slots:',json.dumps(parse.get('slot_spans',[]),ensure_ascii=False,default=str)[:1400])
    print('Resolved arguments:',json.dumps(proposal.get('arguments',{}),ensure_ascii=False,default=str)[:1400])
    print('Verifier:',verifier.get('status'),'Q_sem=',verifier.get('q_sem'),'Q_task=',verifier.get('q_task'))
    print('NO action will execute. Assess the proposed intent AND entity/slot correctness yourself.')
    answer=input('Does the actual model proposal match YOUR goal exactly? [y/n/skip]: ').strip().lower()
    if answer not in ('y','n'):
        print('Skipped; no label saved');return
    row=record_evidence(out=args.out,family=args.family,text=text,expected_intent=args.intent,
                        backend=args.backend,observed=observed,human_label=(answer=='y'),
                        human_attested=True,model_id=model_id)
    print('Saved human-reviewed research row:',json.dumps(row,ensure_ascii=False))
    print('Never commit artifacts/local data to GitHub.')



def session_cli(args):
    """Fast interactive collection: one model load for all human-authored inputs."""
    from src.desktop_app.gui import config_path
    from src.desktop_app.models import Models
    from src.desktop_app.service import DesktopService
    scratch=validate_scratch(args.scratch)
    out=_validate_local_output(args.out)
    saved=json.loads((args.config_file or config_path()).read_text(encoding='utf-8'))
    key='qwen' if args.backend=='qwen' else 'distilbert'
    models=Models()
    try:
        models.load(key,saved['models'][key])
        models.load('verifier',saved['models']['verifier'])
        model_id=getattr(models.loaded['verifier'],'model_id',None)
        if model_id!='sha256:'+R2_SHA:
            raise ValueError('Verifier must be the original R2 SHA-locked checkpoint')
        config={'roots':[str(scratch)],'apps':saved['apps'],
                'nlu_mode':('qwen_only' if args.backend=='qwen' else 'distilbert_only')}
        service=DesktopService(models,config)
        print('Model loaded. Human text only. No actions execute. Type EXIT at family prompt to finish.')
        print('Reuse a family ID for paraphrases and for the other backend; do not copy generated templates.')
        while True:
            family=input('\nFamily ID [EXIT to finish]: ').strip()
            if family.upper()=='EXIT':break
            try:
                split=family_split(family)
            except ValueError as exc:
                print('Invalid:',exc);continue
            print('Preassigned split:',split)
            original_intent=input('Your original intent ['+', '.join(INTENTS)+']: ').strip().upper()
            if original_intent not in INTENTS:
                print('Invalid intent, nothing saved.');continue
            text=input('Your ORIGINAL command (not model-generated): ').strip()
            if not text or len(text)>500:
                print('Invalid/empty text, nothing saved.');continue
            if input('I authored the command and understand its original intent [YES]: ').strip()!='YES':
                print('Not human-attested, nothing saved.');continue
            try:
                check_existing(out,family=family,text=text,backend=args.backend)
                try:
                    observation=service.prepare(text=text)
                finally:
                    service.cancel()
                observed=observation.get('observation') or {}
                proposal=observed.get('action_proposal') or {}
                verifier=observed.get('verifier_result') or {}
                parse=observed.get('parse_result') or {}
                print('Predicted intent:',proposal.get('intent'))
                print('Resolution status:',proposal.get('resolution_status'))
                print('Slots:',json.dumps(parse.get('slot_spans',[]),ensure_ascii=False,default=str)[:1500])
                print('Arguments:',json.dumps(proposal.get('arguments',{}),ensure_ascii=False,default=str)[:1500])
                print('Q_sem:',verifier.get('q_sem'),'Q_task:',verifier.get('q_task'))
                answer=input('Does the proposal EXACTLY match your goal? [y/n/skip]: ').strip().lower()
                if answer not in ('y','n'):
                    print('Skipped, no label.');continue
                result=record_evidence(out=out,family=family,text=text,expected_intent=original_intent,
                      backend=args.backend,observed=observed,human_label=(answer=='y'),
                      human_attested=True,model_id=model_id)
                print('Saved:',result['case_id'],'split:',split,'label:',answer,'task_gold: UNKNOWN')
            except Exception as exc:
                # Never silently mark a model failure as an error-free positive.
                print('Not saved:',type(exc).__name__,str(exc)[:250])
    finally:
        models.unload()

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='cmd',required=True)
    sub.add_parser('init-scratch',help='Create only disposable TEMP test files')
    c=sub.add_parser('collect',help='Capture ONE independent human command and label, never execute')
    c.add_argument('--backend',choices=('qwen','t36'),required=True)
    c.add_argument('--family',required=True,help='Stable human command-family ID across both backends')
    c.add_argument('--intent',choices=INTENTS,required=True,help='Human original goal, before inference')
    c.add_argument('--scratch',required=True,type=Path)
    c.add_argument('--out',required=True,type=Path)
    c.add_argument('--config-file',type=Path)
    batch=sub.add_parser('session',help='Interactive repeated real commands; load one backend once')
    batch.add_argument('--backend',choices=('qwen','t36'),required=True)
    batch.add_argument('--scratch',required=True,type=Path)
    batch.add_argument('--out',required=True,type=Path)
    batch.add_argument('--config-file',type=Path)
    args=p.parse_args(argv)
    if args.cmd=='init-scratch':
        print(json.dumps({'scratch':str(make_scratch()),'note':'No user files were changed.'},indent=2))
    elif args.cmd=='session':
        session_cli(args)
    else:
        collect_cli(args)

if __name__=='__main__':
    main()
