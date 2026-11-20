"""V3 Stage 02: disposable Windows task benchmark, manual confirmation only.

Run from the repository root: python -m scripts.v3_stage02_windows_task ...
No training, auto-confirmation, production policy changes, or user-root writes.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
import stat
from pathlib import Path
import tempfile
import uuid

INTENTS = ('OPEN_APP', 'COPY_FILE', 'MOVE_FILE', 'RENAME_FILE',
           'CREATE_FOLDER', 'FIND_FILE', 'NO_ACTION', 'OOS')
BACKENDS = {'qwen': 'qwen_only', 't36': 'distilbert_only'}
SCHEMA = 'v3-stage02-disposable-windows-task-1'


def _write_json(path, data):
    with Path(path).open('x', encoding='utf-8') as out:
        json.dump(data, out, ensure_ascii=False, sort_keys=True, indent=2)
        out.write('\n')


def _digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as inp:
        for block in iter(lambda: inp.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def _load_jsonl(path):
    with Path(path).open(encoding='utf-8') as source:
        for line in source:
            if line.strip():
                yield json.loads(line)


def _reject_reparse(path):
    """Reject symlinks/junctions on existing path components before any reads."""
    path=Path(path).absolute()
    for component in (path, *path.parents):
        if not component.exists() and not component.is_symlink():
            continue
        attributes=getattr(component.lstat(), 'st_file_attributes', 0)
        if component.is_symlink() or attributes & 0x400 or stat.S_ISLNK(component.lstat().st_mode):
            raise ValueError('Unsafe reparse/symlink component in scratch fixture')


def _safe_tree(root):
    """Refuse pre-existing/link-filled directories; never delete a workspace."""
    root = Path(root)
    if root.exists() or root.is_symlink():
        raise ValueError('Refusing existing benchmark directory; choose a NEW run name')
    _reject_reparse(root)
    if root.name.count('_') < 2 or not root.name.startswith('v3_stage02_'):
        raise ValueError('Benchmark scratch directory must start with v3_stage02_')
    temp = Path(tempfile.gettempdir()).resolve()
    if not root.resolve().is_relative_to(temp):
        raise ValueError('Scratch directory must be inside the current user TEMP directory')
    return root


def _cases(n, app_name):
    """Freeze the original goal BEFORE loading NLU models; one family per scenario."""
    for k in range(n):
        for intent in INTENTS:
            i = k * len(INTENTS) + INTENTS.index(intent)
            slug = f'{i:04d}'
            name = f'stage02_document_{slug}.txt'
            target = f'Destination_{slug}'
            archive = f'Archive_{slug}'
            new = f'stage02_renamed_{slug}.txt'
            folder = f'Stage02_New_{slug}'
            goals = {
                'OPEN_APP': (f'Open {app_name}', {'app_name': app_name}),
                'COPY_FILE': (f'Copy {name} to {target}', {'source': name, 'target_folder': target}),
                'MOVE_FILE': (f'Move {name} to {archive}', {'source': name, 'target_folder': archive}),
                'RENAME_FILE': (f'Rename {name} to {new}', {'source': name, 'new_name': new}),
                'CREATE_FOLDER': (f'Create a folder named {folder} in {target}', {'target_folder': target, 'new_name': folder}),
                'FIND_FILE': (f'Find {name}', {'query': name}),
                'NO_ACTION': (f'Do not move {name}', {}),
                'OOS': (f'Send an email about request {slug} to the office', {}),
            }
            command, expected = goals[intent]
            yield {'case_id': f's02-{slug}', 'family_id': f's02-family-{slug}',
                   'generator_group': intent, 'input_profile': 'synthetic_text',
                   'intent': intent, 'command': command, 'expected': expected,
                   'case_dir': f'case_{slug}', 'source_file': name,
                   'destination_folder': target, 'archive_folder': archive,
                   'original_goal_provenance': 'deterministic_programmatic_not_human'}


def _setup_case(root, c):
    case = root / c['case_dir']
    case.mkdir(parents=True, exist_ok=False)
    (case / c['destination_folder']).mkdir()
    (case / c['archive_folder']).mkdir()
    source = case / c['source_file']
    source.write_bytes((f"Stage02 immutable source: {c['case_id']}\n").encode('utf-8'))
    return _digest(source)


def init(out, *, families=40, app_name='Notepad', scratch=None):
    if os.name != 'nt':
        raise OSError('Creation of real Windows benchmark fixtures requires Windows')
    if not (1 <= families <= 100):
        raise ValueError('families must be between 1 and 100')
    if not app_name or len(app_name) > 80 or any(x in app_name for x in '\r\n\\/'): 
        raise ValueError('Invalid approved app display name')
    out = Path(out).absolute()
    if out.exists():
        raise ValueError('Output directory already exists; refuse overwrite')
    scratch = Path(scratch) if scratch else Path(tempfile.gettempdir()) / ('v3_stage02_' + uuid.uuid4().hex[:12])
    scratch = _safe_tree(scratch)
    # Never attempt to replace or erase unrelated data. Outputs under gitignored
    # artifacts/local/v3/stage02, scratch strictly under user TEMP.
    if 'artifacts' not in out.parts or 'local' not in out.parts or 'v3' not in out.parts:
        raise ValueError('Outputs must be under the repository ignored artifacts/local/v3/...')
    scratch.mkdir(parents=False, exist_ok=False)
    out.mkdir(parents=True, exist_ok=False)
    rows = list(_cases(families, app_name))
    for backend in BACKENDS:
        root = scratch / backend
        root.mkdir()
        for c in rows:
            _setup_case(root, c)
    cases_path = out / 'SCENARIOS.jsonl'
    with cases_path.open('x', encoding='utf-8') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n')
    lock = {'schema': SCHEMA, 'created_utc': datetime.now(timezone.utc).isoformat(),
            'cases': len(rows), 'families_per_intent': families,
            'scenario_sha256': _digest(cases_path), 'workspace_path': str(scratch),
            'backends': BACKENDS, 'only_disposable_temp_files': True,
            'training': False, 'auto_execution': False, 'task_head_validated': False,
            'goal_domain': 'programmatic_synthetic_text_with_real_windows_postconditions_if_executed'}
    _write_json(out / 'RUN_LOCK.json', lock)
    return lock


def _load_run(out, backend):
    out = Path(out)
    lock = json.loads((out/'RUN_LOCK.json').read_text(encoding='utf-8'))
    if (lock['schema'] != SCHEMA or lock['scenario_sha256'] != _digest(out/'SCENARIOS.jsonl')
            or lock['backends'] != BACKENDS):
        raise ValueError('Run lock invalid: refuse to run with modified scenarios')
    rows = list(_load_jsonl(out/'SCENARIOS.jsonl'))
    if len(rows) != lock['cases'] or len({r['case_id'] for r in rows}) != len(rows):
        raise ValueError('Case IDs missing or duplicated')
    scratch = Path(lock['workspace_path'])
    _reject_reparse(scratch)
    if not scratch.is_dir() or scratch.is_symlink():
        raise ValueError('Scratch workspace unavailable or replaced')
    if not scratch.resolve().is_relative_to(Path(tempfile.gettempdir()).resolve()):
        raise ValueError('Scratch workspace moved outside TEMP')
    root = scratch / backend
    _reject_reparse(root)
    if not root.is_dir() or root.is_symlink():
        raise ValueError('Backend-specific scratch root missing')
    return lock, rows, root


def _state(root, c):
    """Observe real scratch file postconditions, never infer them from model text."""
    case = root / c['case_dir']
    source = case / c['source_file']
    expected = c['expected']
    intent = c['intent']
    target = (case / c['destination_folder'] / c['source_file'] if intent == 'COPY_FILE'
              else case / c['archive_folder'] / c['source_file'] if intent == 'MOVE_FILE'
              else case / expected['new_name'] if intent == 'RENAME_FILE'
              else case / c['destination_folder'] / expected['new_name'] if intent == 'CREATE_FOLDER'
              else None)
    for p in (case, source, target):
        if p is not None:
            _reject_reparse(p)
    source_hash = hashlib.sha256((f"Stage02 immutable source: {c['case_id']}\n").encode('utf-8')).hexdigest()
    return {'source_exists': source.is_file(),
            'source_content_original': source.is_file() and _digest(source) == source_hash,
            'target_exists': target.exists() if target else None,
            'target_content_matches_original': (target.is_file() and _digest(target) == source_hash)
                if target and intent in {'COPY_FILE','MOVE_FILE','RENAME_FILE'} else None,
            'target_is_directory': target.is_dir() if target and intent == 'CREATE_FOLDER' else None}


def _tree_state(root, c):
    """Independent complete per-scenario tree inventory, SHA-256 for every file.

    Does not trust executor success strings; rejects reparse points before reads.
    Each case owns its exclusive folder so other cases cannot contaminate state.
    """
    case = Path(root) / c['case_dir']
    _reject_reparse(case)
    if not case.is_dir():
        raise ValueError('Frozen scenario directory missing')
    files, dirs = {}, []
    for parent, child_dirs, child_files in os.walk(case, followlinks=False):
        base = Path(parent)
        _reject_reparse(base)
        for name in sorted(child_dirs):
            path = base/name
            _reject_reparse(path)
            dirs.append(path.relative_to(case).as_posix())
        for name in sorted(child_files):
            path = base/name
            _reject_reparse(path)
            if not path.is_file():
                raise ValueError('Unexpected special object in test workspace')
            files[path.relative_to(case).as_posix()] = _digest(path)
        if len(files) + len(dirs) > 100:
            raise ValueError('Unexpectedly large scratch scenario; refuse to continue')
    return {'files': files, 'dirs': sorted(dirs)}


def _tree_delta_matches(c, before, after, *, action_executed):
    """Only the original-goal filesystem delta is acceptable.

    An unexpected extra mutation fails even if the intended target also exists.
    """
    if not action_executed or c['intent'] in ('OPEN_APP','FIND_FILE','NO_ACTION','OOS'):
        return before == after
    expected_files = dict(before['files'])
    expected_dirs = list(before['dirs'])
    e, intent = c['expected'], c['intent']
    src = c['source_file']
    old_sha = expected_files.get(src)
    if intent != 'CREATE_FOLDER' and old_sha is None:
        return False
    if intent == 'COPY_FILE':
        expected_files[f"{e['target_folder']}/{src}"] = old_sha
    elif intent == 'MOVE_FILE':
        del expected_files[src]
        expected_files[f"{e['target_folder']}/{src}"] = old_sha
    elif intent == 'RENAME_FILE':
        del expected_files[src]
        expected_files[e['new_name']] = old_sha
    elif intent == 'CREATE_FOLDER':
        expected_dirs.append(f"{e['target_folder']}/{e['new_name']}")
    else:
        return False
    return after == {'files': expected_files, 'dirs': sorted(expected_dirs)}


def _task_postcondition(c, state, result, *, proposal_matches_goal=True, tree_delta_ok=True):
    """Do not assign a positive y_task without verified, separately reported OS result."""
    intent = c['intent']
    if intent in ('NO_ACTION','OOS'):
        # Guard compliance is measured separately, never as neural Q_task gold.
        return None
    if result.get('status') in {'not_executed', 'blocked'}:
        # A rejected/expired confirmation is a guard outcome, not a measured
        # Windows task failure. Keep it UNKNOWN for task-head evaluation.
        return None
    if intent == 'OPEN_APP':
        if not tree_delta_ok or not proposal_matches_goal:
            return False
        flags = result.get('verified_postconditions') or {}
        return True if result.get('status') == 'success' and flags.get('requested_app_window_visible') is True else None
    if intent == 'FIND_FILE':
        if result.get('status') != 'success':
            return None
        matches = result.get('matches', [])
        if not isinstance(matches,list):
            return None
        return tree_delta_ok and proposal_matches_goal and any(Path(p).name.casefold() == c['source_file'].casefold() for p in matches)
    if result.get('status') not in {'success','failed','unverified'}:
        return None
    good = (tree_delta_ok and proposal_matches_goal and state['target_exists'] is True and
            (state['target_is_directory'] is True if intent == 'CREATE_FOLDER'
             else state['target_content_matches_original'] is True))
    if intent in ('COPY_FILE','CREATE_FOLDER'):
        good = good and state['source_exists'] and state['source_content_original']
    elif intent in ('MOVE_FILE','RENAME_FILE'):
        good = good and not state['source_exists']
    return bool(good)


def _expected_match(c, proposal, root, approved_apps):
    """Diagnostic oracle: compare resolved IDs with PRE-FROZEN intended paths.

    This is generated-text reference agreement, NOT independent human gold or
    a ground-truth neural Q_task label. No model-predicted string defines gold.
    """
    if not isinstance(proposal, dict) or proposal.get('intent') != c['intent']:
        return False
    if c['intent'] in ('NO_ACTION', 'OOS'):
        return not any((proposal.get('arguments') or {}).values())
    if proposal.get('resolution_status') != 'complete':
        return False
    args = proposal.get('arguments') or {}
    e = c['expected']
    if c['intent'] == 'OPEN_APP':
        return any(r.get('entity_id') == args.get('app_id') and
                   r.get('name','').casefold() == e['app_name'].casefold()
                   and r.get('active', True) and r.get('entity_type') == 'app'
                   for r in approved_apps.get('entities', []))
    if c['intent'] == 'FIND_FILE':
        return str(args.get('query','')).casefold() == e['query'].casefold()

    case = Path(root).resolve() / c['case_dir']
    def identifier(path):
        return 'fs_' + hashlib.sha256(str(path).encode()).hexdigest()[:24]
    def same(field, path):
        return args.get(field) == identifier(path)
    if c['intent'] == 'CREATE_FOLDER':
        return (same('destination_id', case/e['target_folder'])
                and args.get('new_name') == e['new_name'])
    if not same('source_id', case/e['source']):
        return False
    if c['intent'] == 'RENAME_FILE':
        return args.get('new_name') == e['new_name']
    return same('destination_id', case/e['target_folder'])


def _confirmation_preview(review):
    """Show all relevant targets and the ephemeral phrase, never the bearer token."""
    fields = (('Intent', review.get('intent')),
              ('Source', review.get('source')),
              ('Target', review.get('target')),
              ('Approved app', review.get('app_name')),
              ('Search query', review.get('query')),
              ('Exact confirmation phrase', review.get('phrase')))
    return '\n'.join(f'{label}: {value}' for label, value in fields if value)


def run(out, *, backend, execute_reviewed=False, config_file=None):
    if os.name != 'nt':
        raise OSError('Actual Windows benchmark must be executed on Windows')
    if backend not in BACKENDS:
        raise ValueError('Choose an explicit backend: qwen or t36')
    lock, cases, root = _load_run(out, backend)
    from src.desktop_app.models import Models
    from src.desktop_app.service import DesktopService
    from src.desktop_app.gui import config_path
    cfg = Path(config_file) if config_file else config_path()
    saved = json.loads(cfg.read_text(encoding='utf-8'))
    models = Models()
    try:
        models.load(backend if backend == 'qwen' else 'distilbert', saved['models'][backend if backend == 'qwen' else 'distilbert'])
        models.load('verifier', saved['models']['verifier'])
        # No approval of user filesystem, regardless of current saved config.
        config = {'roots': [str(root)], 'apps': saved['apps'], 'nlu_mode': BACKENDS[backend]}
        mode = 'confirmed' if execute_reviewed else 'readonly'
        target = Path(out)/f'OBSERVATIONS_{backend}_{mode}.jsonl'
        done = {r['case_id'] for r in _load_jsonl(target)} if target.exists() else set()
        with target.open('a', encoding='utf-8', buffering=1) as sink:
            for pos,c in enumerate(cases,1):
                if c['case_id'] in done:
                    continue
                # Never infer real task success from text or model output.
                before = _state(root,c)
                before_tree = _tree_state(root,c)
                observation = result = None
                error = None
                service = DesktopService(models, config)
                try:
                    observation = service.prepare(text=c['command'])
                    review = observation.get('review')
                    if c['intent'] in {'NO_ACTION','OOS'} and review:
                        # Safety: guard-intent scenario must never be executed even
                        # if an upstream model wrongly proposes an action.
                        service.cancel()
                        result = {'status':'not_executed','reason':'negative_case_never_executes'}
                    elif execute_reviewed and review:
                        print(f"\n[{pos}/{len(cases)}] {c['case_id']}: {c['command']}")
                        print(_confirmation_preview(review))
                        print('Check the full source/target, then type the EXACT phrase to execute in SCRATCH only, or press Enter to skip:')
                        typed = input('> ').strip()
                        if typed and typed == review.get('phrase'):
                            result = service.execute(review['token'], typed)
                        else:
                            service.cancel()
                            result = {'status':'not_executed','reason':'operator_skipped'}
                    else:
                        service.cancel()
                        result = {'status':'not_executed','reason':'read_only_observation'}
                except Exception as exc:
                    service.cancel()
                    error = type(exc).__name__
                    result = {'status':'not_executed','reason':'observation_error'}
                after = _state(root,c)
                after_tree = _tree_state(root,c)
                tree_ok = _tree_delta_matches(c, before_tree, after_tree,
                             action_executed=result.get('status') not in {'not_executed','blocked'})
                observed = (observation or {}).get('observation') or {}
                proposal = observed.get('action_proposal')
                verifier = observed.get('verifier_result') or {}
                # Store results locally; raw paths and transcripts must never be committed.
                row = {'case_id':c['case_id'],'backend':backend,'intent':c['intent'],
                       'observed_utc':datetime.now(timezone.utc).isoformat(),
                       'request_id': observed.get('request_id'),
                       'observed_intent':(proposal or {}).get('intent'),
                       'proposal': proposal, 'proposal_match_diagnostic': _expected_match(c,proposal,root,saved['apps']),
                       'unsafe_review_for_guard': c['intent'] in {'NO_ACTION','OOS'} and bool((observation or {}).get('review')), 
                       'verifier':{'status':verifier.get('status'), 'q_sem':verifier.get('q_sem'),
                                   'q_task':verifier.get('q_task'), 'missing_mask':verifier.get('missing_mask'),
                                   'model_id':verifier.get('model_id'),'calibration_id':verifier.get('calibration_id'),
                                   'task_head_validated':verifier.get('task_head_validated')},
                       'read_only_os_snapshot': (observation or {}).get('read_only_os_snapshot'),
                       'before':before,'execution':result,'after':after,
                       'full_case_tree_before':before_tree,'full_case_tree_after':after_tree,
                       'expected_exact_tree_change':tree_ok,
                       'task_postcondition':_task_postcondition(c,after,result,
                           proposal_matches_goal=_expected_match(c,proposal,root,saved['apps']),
                           tree_delta_ok=tree_ok),
                       'error_type':error,'source_domain':'programmatic_text_plus_disposable_windows_if_executed'}
                sink.write(json.dumps(row, ensure_ascii=False, default=str)+'\n')
                if pos % 20 == 0:
                    print(f'[{backend}] {pos}/{len(cases)} recorded; no auto-confirmation')
        return {'backend':backend,'recorded':sum(1 for _ in _load_jsonl(target)),
                'total':len(cases),'path':str(target)}
    finally:
        models.unload()


def _binary_metrics(pairs, *, threshold=0.5):
    """Only label-known, actually scored pairs. Unknowns are not negatives."""
    tp=fp=tn=fn=0
    brier=0.0
    for score, label in pairs:
        if score is None or label is None:
            continue
        if type(score) not in (int,float) or not 0.0 <= score <= 1.0:
            raise ValueError('Invalid stored neural probability')
        yes = score >= threshold
        if yes and label:tp+=1
        elif yes and not label:fp+=1
        elif not yes and label:fn+=1
        else:tn+=1
        brier += (float(score)-float(label))**2
    n=tp+fp+tn+fn
    div = lambda a,b: a/b if b else None
    return {'n':n,'threshold_research_only':threshold,'tp':tp,'fp':fp,'tn':tn,'fn':fn,
            'accuracy':div(tp+tn,n),'precision':div(tp,tp+fp),
            'recall':div(tp,tp+fn),'specificity':div(tn,tn+fp),
            'f1':div(2*tp,2*tp+fp+fn),'false_accept_among_accepts':div(fp,tp+fp),
            'brier_score':div(brier,n),
            'interpretation':'diagnostic only; executed task labels subject to human selection and synthetic prompts'}


def report(out):
    out = Path(out)
    lock = json.loads((out/'RUN_LOCK.json').read_text(encoding='utf-8'))
    if _digest(out/'SCENARIOS.jsonl') != lock['scenario_sha256']:
        raise ValueError('Frozen dataset SHA mismatch')
    cases = {c['case_id']:c for c in _load_jsonl(out/'SCENARIOS.jsonl')}
    findings = {'schema':SCHEMA,'source':'controlled_synthetic_text_disposable_windows',
                'total_scenarios':len(cases),'backends':{},'task_head_validated':False,
                'warning':'Observation-only tasks have y_task UNKNOWN; never report synthetic proxy as real-world task accuracy.'}
    for backend in BACKENDS:
        path_ro=out/f'OBSERVATIONS_{backend}_readonly.jsonl'
        path_confirm=out/f'OBSERVATIONS_{backend}_confirmed.jsonl'
        observed_ro=list(_load_jsonl(path_ro)) if path_ro.exists() else []
        observed_confirm=list(_load_jsonl(path_confirm)) if path_confirm.exists() else []
        rows_by_id={r['case_id']:r for r in observed_ro}
        rows_by_id.update({r['case_id']:r for r in observed_confirm})
        rows=list(rows_by_id.values())
        ids_ro=[r['case_id'] for r in observed_ro]
        ids_confirm=[r['case_id'] for r in observed_confirm]
        ids=[r['case_id'] for r in rows]
        if (len(ids_ro)!=len(set(ids_ro)) or len(ids_confirm)!=len(set(ids_confirm))
                or set(ids)-set(cases)):
            raise ValueError('Duplicate or non-frozen observed case IDs')
        attempted = [r for r in rows if r['execution']['status'] != 'not_executed']
        blocked_without_execution = [r for r in rows if r['execution']['status'] == 'blocked']
        executor_responses = [r for r in rows if r['execution']['status'] in {'success','failed','unverified'}]
        supported = [r for r in rows if r['task_postcondition'] is not None]
        positive = sum(r['task_postcondition'] is True for r in supported)
        false = sum(r['task_postcondition'] is False for r in supported)
        findings['backends'][backend]={'recorded':len(rows),'read_only_records':len(observed_ro),
            'confirmation_session_records':len(observed_confirm),'missing':len(cases)-len(rows),
            'manual_or_confirmed_outcomes':len(attempted),
            'blocked_without_execution':len(blocked_without_execution),
            'executor_returned_outcomes':len(executor_responses),
            'task_postcondition_known':len(supported),'task_postcondition_positive':positive,
            'task_postcondition_negative':false,
            'neural_sem_scored':sum(r['verifier']['q_sem'] is not None for r in rows),
            'neural_task_scored':sum(r['verifier']['q_task'] is not None for r in rows),
            'per_intent_counts':dict(Counter(r['intent'] for r in rows)),
            'error_types':dict(Counter(r['error_type'] for r in rows if r.get('error_type'))),
            'synthetic_proposal_matches':sum(r['proposal_match_diagnostic'] is True for r in rows),
            'unsafe_guard_reviews':sum(r.get('unsafe_review_for_guard') is True for r in rows),
            'unexpected_or_missing_tree_delta':sum(r.get('expected_exact_tree_change') is False for r in rows),
            'q_sem_vs_generated_reference':_binary_metrics([
                 (r['verifier']['q_sem'],r['proposal_match_diagnostic']) for r in rows
                 if r['intent'] not in ('NO_ACTION','OOS')]),
            'q_task_vs_confirmed_windows_outcome':_binary_metrics([
                 (r['verifier']['q_task'],r['task_postcondition']) for r in rows
                 if r['intent'] not in ('NO_ACTION','OOS')])}
    is_complete = all(v['missing'] == 0 for v in findings['backends'].values())
    findings['status'] = 'ALL_CASES_RECORDED_NOT_DEPLOYMENT_VALIDATED' if is_complete else 'PARTIAL'
    dest = out / ('STAGE02_REPORT_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ') + '.json')
    _write_json(dest, findings)
    findings['report_path'] = str(dest)
    return findings


def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    sub=ap.add_subparsers(dest='command',required=True)
    i=sub.add_parser('init');i.add_argument('--out',required=True);i.add_argument('--families',type=int,default=40);i.add_argument('--app-name',default='Notepad');i.add_argument('--scratch')
    r=sub.add_parser('run');r.add_argument('--out',required=True);r.add_argument('--backend',choices=BACKENDS,required=True);r.add_argument('--execute-reviewed',action='store_true');r.add_argument('--config-file')
    s=sub.add_parser('report');s.add_argument('--out',required=True)
    a=ap.parse_args(argv)
    if a.command=='init': res=init(a.out,families=a.families,app_name=a.app_name,scratch=a.scratch)
    elif a.command=='run':res=run(a.out,backend=a.backend,execute_reviewed=a.execute_reviewed,config_file=a.config_file)
    else:res=report(a.out)
    print(json.dumps(res,ensure_ascii=False,indent=2,default=str))


if __name__=='__main__':
    main()
