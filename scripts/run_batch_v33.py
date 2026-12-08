"""Run real Qwen + Resolver + V3.3 verifier on a batch with one model load.

Research-only: neither this CLI nor ResearchPipelineV33 authorizes or performs
Windows actions. A virtual inventory, if used, is synthetic and is NOT OS proof.
This CLI reports fixture exact-match separately from verifier model scores.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import time

BASE_SHA = '531e3fdb4d8628c4c133abec3985b3ee61a7bef147c68350f552a544df73376e'
OVERLAY_SHA = '7d757eed618dd7c6cbd603b0fb16dfe33e2a9ae492f30f07ce1659eba5f8cbf0'


def load_cases(path: Path) -> list[dict]:
    payload = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(payload, list) or not payload:
        raise ValueError('Cases must be a nonempty JSON array')
    seen = set()
    for case in payload:
        if not isinstance(case, dict) or not isinstance(case.get('id'), str) or not case['id']:
            raise ValueError('Every case needs a nonempty id')
        if case['id'] in seen:
            raise ValueError('Duplicate case id')
        seen.add(case['id'])
        if not isinstance(case.get('text'), str) or not case['text'].strip():
            raise ValueError('Every case needs nonempty text')
        if not isinstance(case.get('expected_intent'), str):
            raise ValueError('Every case needs expected_intent')
        if ('expected_resolution_status' in case and
                not isinstance(case['expected_resolution_status'], str)):
            raise ValueError('expected_resolution_status must be a string')
        slots = case.get('expected_slots')
        if not isinstance(slots, list) or any(
            not isinstance(s, dict) or set(s) != {'role', 'value'}
            or not isinstance(s['role'], str) or not isinstance(s['value'], str)
            for s in slots
        ):
            raise ValueError('expected_slots must be a list of role/value objects')
    return payload


def load_asr(path: Path):
    """Read previously captured ASRResult, never convert audio to fake text."""
    from src.shared.contracts import ASRResult
    raw = json.loads(path.read_text(encoding='utf-8'))
    payload = raw.get('asr_result', raw) if isinstance(raw, dict) else None
    if not isinstance(payload, dict):
        raise ValueError('ASR input must be an ASRResult JSON object')
    return ASRResult(**payload)


def summarize_case(result: dict, *, case_id: str, text: str,
                   expected: dict | None, elapsed_s: float, source: str) -> dict:
    """Summarize actual output; never infer success from process exit code."""
    nlu = result.get('nlu_result') or {}
    canonical = nlu.get('nlu') or {}
    proposal = result.get('action_proposal') or {}
    verifier = result.get('verifier_result') or {}
    research = result.get('research_v33') or {}
    decision = result.get('decision') or {}
    actual_slots = canonical.get('slots')
    actual_intent = canonical.get('intent')
    actual_resolution = proposal.get('resolution_status')
    expected_resolution = expected.get('expected_resolution_status') if expected is not None else None
    resolution_correct = (None if expected_resolution is None else
                          actual_resolution == expected_resolution)
    intent_correct = None if expected is None else actual_intent == expected['expected_intent']
    slots_correct = None if expected is None else (
        isinstance(actual_slots, list) and
        sorted((x['role'], x['value']) for x in actual_slots) ==
        sorted((x['role'], x['value']) for x in expected['expected_slots'])
    )
    row = {
        'id': case_id, 'source': source, 'text': text, 'expected_intent':
        expected['expected_intent'] if expected is not None else None,
        'actual_intent': actual_intent,
        'expected_slots': expected['expected_slots'] if expected is not None else None,
        'actual_slots': actual_slots,
        'intent_correct': intent_correct, 'slots_exact': slots_correct,
        'fixture_exact': None if expected is None else bool(intent_correct and slots_correct),
        'expected_resolution_status': expected_resolution,
        'resolution_correct': resolution_correct,
        'text_nlu_resolver_pass': (None if expected is None else
            bool(intent_correct and slots_correct and resolution_correct is not False)),
        'backend': nlu.get('backend'), 'nlu_errors': nlu.get('previous_backend_errors', []),
        'resolution_status': actual_resolution,
        'verifier_status': result.get('verifier_state'),
        'q_sem': verifier.get('q_sem'), 'q_task': verifier.get('q_task'),
        'research_route': research.get('route'),
        'research_reason': research.get('reason_code'),
        'decision_route': decision.get('route'),
        'pipeline_status': result.get('pipeline_status'),
        'execution_authorized': result.get('execution_authorized'),
        'elapsed_s': round(elapsed_s, 3),
    }
    if row['execution_authorized'] is not False:
        raise RuntimeError('Safety invariant violated: execution_authorized != False')
    return row


def batch_summary(rows: list[dict]) -> dict:
    fixtures = [r for r in rows if r['fixture_exact'] is not None]
    return {
        'schema_version': 'v33-batch-research-1',
        'total_cases': len(rows),
        'fixture_cases': len(fixtures),
        'fixture_exact_count': sum(r['fixture_exact'] for r in fixtures),
        'text_nlu_resolver_pass_count': sum(r['text_nlu_resolver_pass'] is True for r in fixtures),
        'fixture_exact_fraction': (
            round(sum(r['fixture_exact'] for r in fixtures) / len(fixtures), 4)
            if fixtures else None
        ),
        'by_intent': {k: dict(v) for k, v in sorted(_by_intent(rows).items())},
        'pipeline_status_counts': dict(Counter(r['pipeline_status'] for r in rows)),
        'verifier_status_counts': dict(Counter(r['verifier_status'] for r in rows)),
        'research_route_counts': dict(Counter(r['research_route'] for r in rows)),
        'nlu_failed_count': sum(r['backend'] is None for r in rows),
        'all_execution_unauthorized': all(r['execution_authorized'] is False for r in rows),
        'real_audio_captured_by_this_cli': False,
        'windows_commands_executed': False,
        'calibration_is_deployment_validated': False,
        'note': 'Scripted fixtures are NOT an independent holdout or real ASR benchmark; virtual inventory is NOT Windows evidence.',
    }


def _by_intent(rows: list[dict]) -> dict[str, dict]:
    counts = {}
    for r in rows:
        key = r['expected_intent'] or '(unlabeled ASR)'
        item = counts.setdefault(key, {'cases': 0, 'fixture_exact': 0})
        item['cases'] += 1
        item['fixture_exact'] += (r['fixture_exact'] is True)
    return counts


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root', type=Path, required=True)
    parser.add_argument('--registry', type=Path, required=True)
    parser.add_argument('--base-verifier-dir', type=Path, required=True)
    parser.add_argument('--v31-overlay', type=Path, required=True)
    parser.add_argument('--v31-calibration', type=Path, required=True)
    parser.add_argument('--qwen-adapter-dir', type=Path, required=True)
    parser.add_argument('--virtual-inventory-json', type=Path, help='Synthetic research fixture ONLY')
    parser.add_argument('--cases-json', type=Path, help='Labeled scripted text cases')
    parser.add_argument('--asr-json', type=Path, action='append', default=[], help='Saved real ASRResult JSON; repeat as needed')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args(argv)
    if not args.cases_json and not args.asr_json:
        parser.error('Provide --cases-json and/or --asr-json')

    project_root = args.project_root.resolve()
    sys.path.insert(0, str(project_root))
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from src.resolver.er_runtime import Registry, Resolver
    from src.nlu.unified_runtime import UnifiedNLURuntime
    from src.integration.dry_run import DesktopDryRun
    from src.nlu.model_backends import Qwen4BQLoRABackend
    from src.integration.v33 import DualHeadResearchScorer, VirtualInventory, ResearchPipelineV33

    cases = load_cases(args.cases_json) if args.cases_json else []
    captured = [(p, load_asr(p)) for p in args.asr_json]
    request_ids = {c['id'] for c in cases}
    for _, asr in captured:
        if asr.request_id in request_ids:
            raise ValueError('Duplicate request ID between text fixtures and ASR files')
        request_ids.add(asr.request_id)

    print('[1/3] Loading registry and model weights (one time only)...', flush=True)
    started_load = time.perf_counter()
    registry = Registry.load_json(args.registry)
    virtual_inventory = None
    if args.virtual_inventory_json:
        fixture = json.loads(args.virtual_inventory_json.read_text(encoding='utf-8'))
        if not isinstance(fixture, dict) or set(fixture) != {'workspace_version', 'existing_entity_ids'}:
            raise ValueError('Invalid virtual inventory fixture')
        virtual_inventory = VirtualInventory.for_test(fixture['workspace_version'], fixture['existing_entity_ids'])
    backend = Qwen4BQLoRABackend(args.qwen_adapter_dir)
    scorer = DualHeadResearchScorer.from_release(
        checkpoint_dir=args.base_verifier_dir,
        overlay_path=args.v31_overlay,
        calibration_path=args.v31_calibration,
        registry=registry,
        virtual_inventory=virtual_inventory,
        device=args.device,
        expected_base_sha256=BASE_SHA,
        expected_overlay_sha256=OVERLAY_SHA,
    )
    pipeline = ResearchPipelineV33(
        DesktopDryRun(nlu=UnifiedNLURuntime(Resolver(registry), qwen=backend), verifier=scorer), scorer
    )
    print(f'[2/3] Models ready after {time.perf_counter() - started_load:.1f}s', flush=True)

    input_rows = [ ('text', c['id'], c['text'], c, None) for c in cases ]
    input_rows += [ ('asr', a.request_id, a.recognized_text, None, a) for _, a in captured ]
    from tqdm.auto import tqdm
    outputs, rows = [], []
    for source, id_, text, expected, asr in tqdm(input_rows, desc='Real E2E cases', unit='case'):
        start = time.perf_counter()
        output = (pipeline.run_text(text, request_id=id_)
                  if source == 'text' else pipeline.run_asr(asr))
        row = summarize_case(output, case_id=id_, text=text, expected=expected,
                             elapsed_s=time.perf_counter() - start, source=source)
        outputs.append(output)
        rows.append(row)
        label = 'NLU+ER PASS' if row['text_nlu_resolver_pass'] is True else ('CHECK' if row['text_nlu_resolver_pass'] is False else 'UNLABELED')
        tqdm.write(f"{id_}: {label} | {row['actual_intent']} | {row['resolution_status']} | {row['verifier_status']} | {row['elapsed_s']}s")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / 'results.jsonl').open('w', encoding='utf-8') as handle:
        for result in outputs:
            handle.write(json.dumps(result, ensure_ascii=False, allow_nan=False) + '\n')
    with (args.output_dir / 'cases_summary.jsonl').open('w', encoding='utf-8') as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
    summary = batch_summary(rows)
    (args.output_dir / 'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    print('[3/3] Saved full results and summary to', args.output_dir, flush=True)
    print(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()