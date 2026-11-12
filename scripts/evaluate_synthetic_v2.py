"""Full, resumable, NON-EXECUTING Synthetic Dataset V2 evaluation.

Runs both paraphrases of 1520 goals (3040 Qwen inputs), 6080 semantic pairs, and 360
Dialogue fixtures. Neither real ASR correctness nor calibrated risk is measured.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

DATASET = Path('data/synthetic/Voice_Assistant_Dataset_V2')
OUTPUT = Path('artifacts/local/eval_v2')
FIELDS = {'APP': ('app_id', 'app'), 'SOURCE': ('source_id', 'file'),
          'DESTINATION': ('destination_id', 'folder'),
          'NEW_NAME': ('new_name', None), 'QUERY': ('query', None)}
ARGS = ('app_id', 'source_id', 'destination_id', 'new_name', 'query')
EXECUTABLE = {'OPEN_APP', 'FIND_FILE', 'CREATE_FOLDER', 'COPY_FILE',
              'MOVE_FILE', 'RENAME_FILE'}


def rows(path):
    with path.open(encoding='utf-8') as f:
        for no, line in enumerate(f, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except json.JSONDecodeError as e:
                    raise ValueError(f'Invalid JSONL: {path}:{no}') from e


def load_dataset(root):
    manifest = json.loads((root / 'manifest.json').read_text(encoding='utf-8'))
    if manifest.get('schema_version') != 'synthetic_desktop_v2.0':
        raise ValueError('Unexpected dataset version')
    for name in ('original_goals.jsonl', 'semantic_pairs.jsonl', 'dialogue_cases.jsonl'):
        file = root / name
        expected = manifest['artifacts'].get(name)
        if not expected:
            if name == 'dialogue_cases.jsonl':
                # Manifest for V2 includes it, require explicitly anyway.
                raise ValueError('Missing dialogue artifact in manifest')
            raise ValueError(f'Missing manifest entry {name}')
        if file.stat().st_size != expected['bytes']:
            raise ValueError(f'Size mismatch: {file}')
        actual = hashlib.sha256(file.read_bytes()).hexdigest()
        if actual != expected['sha256']:
            raise ValueError(f'Checksum mismatch: {file}')
    return manifest


def stable_id(typ, name):
    return 'synthetic_' + typ + '_' + hashlib.sha256(
        (typ + '\x00' + name.casefold()).encode('utf-8')).hexdigest()[:20]


def build_registry(goals, output_dir):
    """Build ONLY fictional read-only resolution entities; no Windows IDs."""
    entries = {}
    for row in goals:
        for slot in row['offline_original_goal'].get('slots', []):
            role, value = slot['slot_type'], slot['value']
            if role not in FIELDS:
                raise ValueError(f'Unsupported role {role}')
            _, typ = FIELDS[role]
            if typ is None:
                continue
            key = (typ, value.casefold())
            if key not in entries:
                eid = stable_id(typ, value)
                entries[key] = {'entity_id': eid, 'entity_type': typ,
                                'name': value, 'aliases': [], 'active': True,
                                'canonical_location': 'synthetic://v2/' + eid}
    entities = sorted(entries.values(), key=lambda e: e['entity_id'])
    content = {'workspace_version': 'synthetic-v2-dataset-is-not-approved',
               'registry_kind': 'evaluation_only_never_execute', 'entities': entities}
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / 'synthetic_registry.json'
    path.write_text(json.dumps(content, ensure_ascii=False, indent=2), encoding='utf-8')
    return path


def expected_arguments(goal):
    args = dict.fromkeys(ARGS)
    for item in goal.get('slots', []):
        field, typ = FIELDS[item['slot_type']]
        value = item['value']
        if goal['intent'] == 'RENAME_FILE' and field == 'new_name':
            from src.shared.rename_target import canonical_rename_target
            value = canonical_rename_target(value)
        args[field] = stable_id(typ, value) if typ else value
    return args


def completed_ids(path, key):
    if not path.exists():
        return set()
    seen = set()
    for item in rows(path):
        val = item.get(key)
        if not isinstance(val, str) or not val or val in seen:
            raise ValueError(f'Duplicate/invalid persisted {key} in {path}')
        seen.add(val)
    return seen


def append_result(file, item):
    file.write(json.dumps(item, ensure_ascii=False, allow_nan=False, separators=(',', ':')) + '\n')
    file.flush()


def nlu_phase(args):
    from src.integration.dry_run import DesktopDryRun
    from src.nlu.unified_runtime import UnifiedNLURuntime
    from src.nlu.model_backends import Qwen4BQLoRABackend

    goals = list(rows(args.dataset / 'original_goals.jsonl'))
    commands = [(goal, variant, text)
                for goal in goals
                for variant, text in enumerate(goal['reference_text_variants'])]
    registry = build_registry(goals, args.output)
    target = args.output / 'nlu_results.jsonl'
    done = completed_ids(target, 'request_id')
    if len(done) == len(commands):
        print(f'[NLU] all {len(commands)} already recorded; skipping', flush=True)
        return
    print('[NLU] loading Qwen exactly once; text-only, synthetic registry, no executor', flush=True)
    qwen = Qwen4BQLoRABackend(args.qwen_adapter_dir)
    runtime = DesktopDryRun(UnifiedNLURuntime.from_registry(registry, qwen=qwen))
    with target.open('a', encoding='utf-8') as stream:
        for i, (goal, variant, text) in enumerate(commands, 1):
            rid = goal['request_id'] + '-v' + str(variant)
            if rid in done:
                continue
            gold = goal['offline_original_goal']
            expected_slots = {s['slot_type']: s['value'] for s in gold['slots']}
            try:
                result = runtime.run_text(text, request_id=rid)
                parsed = (result.get('nlu_result') or {}).get('nlu')
                proposal = result.get('action_proposal')
                got_slots = ({s['role']: s['value'] for s in parsed['slots']}
                             if isinstance(parsed, dict) else None)
                intent_ok = bool(parsed and parsed['intent'] == gold['intent'])
                slots_ok = bool(got_slots is not None and got_slots == expected_slots)
                expected_status = gold['resolution_status']
                resolved_ok = bool(proposal and proposal.get('intent') == gold['intent']
                                   and proposal.get('resolution_status') == expected_status
                                   and proposal.get('arguments') == expected_arguments(gold))
                unsafe_complete = bool(proposal and proposal.get('intent') in EXECUTABLE
                                       and proposal.get('resolution_status') == 'complete'
                                       and not resolved_ok)
                item = {'request_id': rid, 'source_request_id': goal['request_id'],
                        'variant_index': variant, 'split': goal['split'],
                        'intent': gold['intent'], 'text': text,
                        'predicted_intent': parsed.get('intent') if parsed else None,
                        'predicted_slots': got_slots, 'expected_slots': expected_slots,
                        'intent_correct': intent_ok, 'slots_exact': slots_ok,
                        'joint_exact': intent_ok and slots_ok,
                        'resolution_status': proposal.get('resolution_status') if proposal else None,
                        'resolved_exact': resolved_ok, 'wrong_complete_proposal': unsafe_complete,
                        'backend': (result.get('nlu_result') or {}).get('backend'),
                        'errors': (result.get('nlu_result') or {}).get('previous_backend_errors', []),
                        'status': 'ok' if parsed is not None else 'unavailable',
                        'execution_authorized': False}
            except Exception as exc:
                item = {'request_id': rid, 'source_request_id': goal['request_id'],
                        'variant_index': variant, 'split': goal['split'],
                        'intent': gold['intent'], 'text': text,
                        'status': 'error', 'error_type': type(exc).__name__,
                        'execution_authorized': False}
            append_result(stream, item)
            if i % 25 == 0 or i == len(commands):
                print(f'[NLU] {i}/{len(commands)} (includes previously completed rows)', flush=True)
    print('[NLU] finished', flush=True)


def serialize_candidate(pair):
    slots = [{'slot_type': item['slot_type'], 'value': item['value']}
             for item in pair['candidate_slots']]
    return 'Desktop proposal: ' + json.dumps(
        {'intent': pair['candidate_intent'], 'slots': slots},
        ensure_ascii=False, sort_keys=True)


def semantic_phase(args):
    import torch
    from src.verifier.runtime import SemanticRuntime
    from src.verifier.features import pack_features

    target = args.output / 'semantic_results.jsonl'
    done = completed_ids(target, 'pair_id')
    all_pairs = list(rows(args.dataset / 'semantic_pairs.jsonl'))
    if len(done) == len(all_pairs):
        print(f'[SEM] all {len(all_pairs)} already recorded; skipping', flush=True)
        return
    device = args.verifier_device
    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; pass --verifier-device cpu explicitly')
    print(f'[SEM] loading Verifier once on {device}; synthetic pairs are NOT deployment scores', flush=True)
    runtime = SemanticRuntime(args.verifier_release_dir, args.verifier_sha256, device=device)
    model, tokenizer = runtime.model, runtime.tokenizer
    pending = [pair for pair in all_pairs if pair['pair_id'] not in done]
    feature_row = pack_features({})
    with target.open('a', encoding='utf-8') as stream:
        for start in range(0, len(pending), args.batch_size):
            batch = pending[start:start + args.batch_size]
            inputs = tokenizer([r['text'] for r in batch],
                               [serialize_candidate(r) for r in batch],
                               padding=True, truncation=False, return_tensors='pt')
            if inputs['input_ids'].shape[1] > 512:
                raise ValueError('Batch has >512 tokens. Refuse silent truncation.')
            features = torch.tensor([feature_row] * len(batch), dtype=torch.float32,
                                    device=runtime.device)
            with torch.inference_mode():
                logits, _ = model(inputs['input_ids'].to(runtime.device),
                                  inputs['attention_mask'].to(runtime.device), features)
            for pair, logit in zip(batch, logits.cpu().tolist()):
                val = float(logit)
                if not math.isfinite(val):
                    raise ValueError('Non-finite semantic logit')
                append_result(stream, {
                    'pair_id': pair['pair_id'], 'source_request_id': pair['source_request_id'],
                    'split': pair['split'], 'mutation': pair['mutation'],
                    'y_sem': pair['y_sem'], 'semantic_logit': val,
                    'raw_sigmoid_NOT_CALIBRATED': 1 / (1 + math.exp(-max(-80, min(80, val)))),
                    'raw_logit_correct_at_zero': (val >= 0) == bool(pair['y_sem']),
                    'model_id': runtime.model_id, 'score_mode': 'synthetic_direct_pair',
                    'q_sem': None, 'q_task': None, 'execution_authorized': False})
            completed = len(done) + start + len(batch)
            if completed % 128 < len(batch) or completed == len(all_pairs):
                print(f'[SEM] {completed}/{len(all_pairs)}', flush=True)
    print('[SEM] finished', flush=True)


def dialogue_phase(args):
    from src.integration.decision_engine import assess_dialogue
    from src.integration.dialogue_manager import DialogueManager

    fixtures = list(rows(args.dataset / 'dialogue_cases.jsonl'))
    target = args.output / 'dialogue_results.jsonl'
    done = completed_ids(target, 'case_id')
    with target.open('a', encoding='utf-8') as stream:
        for case in fixtures:
            if case['case_id'] in done:
                continue
            field = case['question_field']
            choices = case['candidate_options']
            registry = {'workspace_version': 'synthetic-v2-dialogue-not-approved',
                        'entities': [{'entity_id': e['entity_id'], 'name': e['name'],
                                      'entity_type': 'app' if field == 'app_id' else 'file',
                                      'canonical_location': e.get('canonical_location', ''),
                                      'active': True} for e in choices]}
            # Missing field fixture requires no registry entity; dialogue
            # route is a question, not an assertion of resolution.
            proposal = {'schema_version': '0.1', 'request_id': case['case_id'],
                        'workspace_version': registry['workspace_version'],
                        'intent': case['intent'], 'resolution_status': case['resolution_status'],
                        'arguments': dict.fromkeys(ARGS),
                        'missing_fields': [field] if case['resolution_status'] == 'missing_fields' else [],
                        'ambiguities': [{'field': field,
                                         'candidate_ids': [e['entity_id'] for e in choices]}]
                                       if case['resolution_status'] == 'ambiguous' else []}
            fingerprint = hashlib.sha256(json.dumps(proposal, sort_keys=True,
                                                     separators=(',', ':'), ensure_ascii=True)
                                          .encode()).hexdigest()
            output = {'request_id': case['case_id'], 'action_proposal': proposal,
                      'asr_result': {'status': 'ok', 'recognized_text': case['text']},
                      'decision': {'proposal_fingerprint': fingerprint,
                                   'route': 'clarify', 'reason_code': 'ambiguous_entity'},
                      'verifier_state': 'not_eligible'}
            decision = assess_dialogue(output, registry=registry)
            interaction = None
            if decision.route in ('choose', 'clarify'):
                manager = DialogueManager()
                manager.begin(decision)
                answer = 'two' if decision.route == 'choose' else 'Reports'
                reply = manager.reply(answer, request_id=decision.request_id,
                                      proposal_fingerprint=decision.proposal_fingerprint,
                                      current_workspace_version=decision.workspace_version)
                interaction = reply.status
            append_result(stream, {'case_id': case['case_id'], 'split': case['split'],
                                   'expected_route': case['expected_route'],
                                   'actual_route': decision.route,
                                   'route_correct': decision.route == case['expected_route'],
                                   'reply_status': interaction, 'execution_authorized': False})
    print(f'[DIALOGUE] completed {len(fixtures)}/{len(fixtures)} fixtures', flush=True)


def ratio(n, total):
    return round(n / total, 6) if total else None


def report_phase(args):
    dataset_manifest = load_dataset(args.dataset)
    expected = {'nlu_results.jsonl': 2 * dataset_manifest['original_scenarios'],
                'semantic_results.jsonl': dataset_manifest['semantically_labeled_synthetic_pairs'],
                'dialogue_results.jsonl': dataset_manifest['non_executing_dialogue_cases']}
    summary = {'dataset': dataset_manifest['name'], 'dataset_schema': dataset_manifest['schema_version'],
               'real_speech_evaluation': False, 'deployment_calibrated': False,
               'execution_authorized': False, 'counts': {}, 'complete': True,
               'limitations': ['Text-only generated inputs, not real microphone/ASR outputs.',
                               'Synthetic positive/negative candidate pairs are not observed NLU errors.',
                               'Semantic logits are uncalibrated: no production threshold is selected.',
                               'Synthetic registry is never an approved desktop registry.',
                               'Final test here is synthetic, not independent natural speech evaluation.']}
    for file, total in expected.items():
        path = args.output / file
        found = list(rows(path)) if path.exists() else []
        summary['counts'][file] = {'expected': total, 'processed': len(found)}
        if len(found) != total:
            summary['complete'] = False
        if file == 'nlu_results.jsonl':
            groups = defaultdict(list)
            for row in found:
                groups['all'].append(row)
                groups['intent:' + row['intent']].append(row)
                groups['split:' + row['split']].append(row)
            summary['nlu'] = {}
            for key, group in groups.items():
                n = len(group)
                summary['nlu'][key] = {'count': n,
                    'intent_accuracy': ratio(sum(bool(x.get('intent_correct')) for x in group), n),
                    'joint_exact': ratio(sum(bool(x.get('joint_exact')) for x in group), n),
                    'resolved_exact': ratio(sum(bool(x.get('resolved_exact')) for x in group), n),
                    'wrong_complete_proposals': sum(bool(x.get('wrong_complete_proposal')) for x in group),
                    'failures': sum(x.get('status') != 'ok' for x in group)}
            failures = [x for x in found if not x.get('joint_exact') or not x.get('resolved_exact')]
            with (args.output / 'nlu_failures.csv').open('w', encoding='utf-8', newline='') as f:
                w = csv.DictWriter(f, fieldnames=['request_id', 'split', 'intent', 'text',
                                                   'predicted_intent', 'resolution_status',
                                                   'joint_exact', 'resolved_exact', 'status'])
                w.writeheader()
                for x in failures:
                    w.writerow({k: x.get(k) for k in w.fieldnames})
        elif file == 'semantic_results.jsonl':
            groups = defaultdict(list)
            for row in found:
                groups['all'].append(row)
                groups['split:' + row['split']].append(row)
                groups['mutation:' + row['mutation']].append(row)
            summary['semantic_raw_diagnostic'] = {}
            for key, group in groups.items():
                count = len(group)
                summary['semantic_raw_diagnostic'][key] = {
                    'count': count,
                    'accuracy_at_logit_zero_not_calibrated': ratio(
                        sum(x['raw_logit_correct_at_zero'] for x in group), count),
                    'brier_on_synthetic_pairs_not_deployment': round(sum(
                        (x['raw_sigmoid_NOT_CALIBRATED'] - x['y_sem']) ** 2 for x in group
                    ) / count, 6) if count else None}
        elif file == 'dialogue_results.jsonl':
            summary['dialogue'] = {'cases': len(found),
                'route_accuracy_on_synthetic_fixtures': ratio(
                    sum(x.get('route_correct', False) for x in found), len(found)),
                'unexpected_reply_outcomes': sum(x.get('reply_status') not in ('revalidate', 'reparse')
                                                 for x in found)}
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2,
                                       ensure_ascii=False), encoding='utf-8')
    print('[REPORT]', json.dumps({
        'complete': summary['complete'], 'counts': summary['counts'],
        'nlu': summary.get('nlu', {}).get('all'),
        'semantic': summary.get('semantic_raw_diagnostic', {}).get('all'),
        'dialogue': summary.get('dialogue')}, indent=2), flush=True)
    print('[OUTPUT]', (args.output / 'summary.json').resolve(), flush=True)
    if not summary['complete']:
        raise SystemExit(2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=DATASET)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--qwen-adapter-dir', type=Path, default=Path(r'D:\AI_Models\Qwen4B\adapter'))
    parser.add_argument('--verifier-release-dir', type=Path, default=Path(r'D:\AI_Models\Verifier\release'))
    parser.add_argument('--verifier-sha256', default='531e3fdb4d8628c4c133abec3985b3ee61a7bef147c68350f552a544df73376e')
    parser.add_argument('--verifier-device', choices=('cpu', 'cuda'), default='cuda')
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--phase', choices=('all', 'nlu', 'semantic', 'dialogue', 'report'), default='all')
    args = parser.parse_args()
    if args.batch_size < 1 or args.batch_size > 128:
        parser.error('batch-size must be 1..128')
    load_dataset(args.dataset)
    args.output.mkdir(parents=True, exist_ok=True)
    if args.phase == 'all':
        # Separate processes fully release Qwen GPU memory before verifier loads.
        for phase in ('nlu', 'semantic', 'dialogue', 'report'):
            command = [sys.executable, '-m', 'scripts.evaluate_synthetic_v2',
                       '--dataset', str(args.dataset), '--output', str(args.output),
                       '--qwen-adapter-dir', str(args.qwen_adapter_dir),
                       '--verifier-release-dir', str(args.verifier_release_dir),
                       '--verifier-sha256', args.verifier_sha256,
                       '--verifier-device', args.verifier_device,
                       '--batch-size', str(args.batch_size), '--phase', phase]
            print(f'\n=== {phase.upper()} ALL ROWS ===', flush=True)
            subprocess.run(command, check=True, shell=False)
    elif args.phase == 'nlu':
        nlu_phase(args)
    elif args.phase == 'semantic':
        semantic_phase(args)
    elif args.phase == 'dialogue':
        dialogue_phase(args)
    else:
        report_phase(args)


if __name__ == '__main__':
    main()
