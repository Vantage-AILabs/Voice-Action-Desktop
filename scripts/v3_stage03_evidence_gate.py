"""Stage 03: conservative evidence audit, BEFORE any R2 recalibration.

This tool never trains, executes a desktop action, imports model weights, or changes a
runtime policy. It only reads Stage-02 logs and separately supplied human-grounded
Stage-03 records and writes a summary without transcripts or absolute paths.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

SCHEMA = 'v3-stage03-evidence-gate-1'
RECORD_SCHEMA = 'v3-stage03-human-evidence-1'
R2_INTENTS = frozenset({'OPEN_APP', 'COPY_FILE', 'MOVE_FILE', 'RENAME_FILE', 'CREATE_FOLDER'})
GUARD_INTENTS = frozenset({'FIND_FILE', 'NO_ACTION', 'OOS'})
ALL_INTENTS = R2_INTENTS | GUARD_INTENTS
BACKENDS = ('qwen', 't36')
SPLITS = ('temperature_calibration', 'policy_tuning', 'final_test')
EXECUTED_STATUSES = frozenset({'success', 'failed', 'unverified'})


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open('r', encoding='utf-8') as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if any(not isinstance(row, dict) for row in rows):
        raise ValueError(f'Non-object JSON line in {path.name}')
    return rows


def keyed(rows: list[dict], case_ids: set[str], source: str) -> dict[str, dict]:
    indexed = {}
    for row in rows:
        cid = row.get('case_id')
        if not isinstance(cid, str) or cid not in case_ids:
            raise ValueError(f'Unknown case_id in {source}')
        if cid in indexed:
            raise ValueError(f'Duplicate case_id in {source}')
        indexed[cid] = row
    return indexed


def audit_stage02(directory: Path) -> dict:
    """Inspect frozen Stage-02 benchmark without treating it as S3 human gold."""
    directory = Path(directory)
    lock_path = directory / 'RUN_LOCK.json'
    scenarios_path = directory / 'SCENARIOS.jsonl'
    lock = json.loads(lock_path.read_text(encoding='utf-8'))
    if lock.get('schema') != 'v3-stage02-disposable-windows-task-1':
        raise ValueError('Unsupported Stage-02 lock schema')
    if digest(scenarios_path) != lock.get('scenario_sha256'):
        raise ValueError('Frozen Stage-02 scenarios were modified')
    scenarios = read_jsonl(scenarios_path)
    ids = [r.get('case_id') for r in scenarios]
    if (len(scenarios) != lock.get('cases') or len(set(ids)) != len(ids)
            or not all(isinstance(cid, str) for cid in ids)):
        raise ValueError('Stage-02 case count or IDs invalid')
    if any(r.get('original_goal_provenance') != 'deterministic_programmatic_not_human'
           for r in scenarios):
        raise ValueError('Unrecognized Stage-02 original-goal provenance')
    by_id = {r['case_id']: r for r in scenarios}
    result = {
        'stage02_run_lock_sha256': digest(lock_path),
        'frozen_scenario_sha256': digest(scenarios_path),
        'frozen_scenario_count_per_backend': len(scenarios),
        'original_goal': 'synthetic_programmatic_not_human',
        'backends': {},
    }
    for backend in BACKENDS:
        ro = read_jsonl(directory / f'OBSERVATIONS_{backend}_readonly.jsonl')
        confirmed = read_jsonl(directory / f'OBSERVATIONS_{backend}_confirmed.jsonl')
        r = keyed(ro, set(ids), f'{backend} readonly')
        c = keyed(confirmed, set(ids), f'{backend} confirmed')
        merged = dict(r)
        merged.update(c)
        known, positives, negatives, scored = 0, 0, 0, 0
        intents = Counter()
        issues = Counter()
        for cid, row in merged.items():
            original = by_id[cid]
            intent = original['intent']
            if row.get('backend') != backend or row.get('intent') != intent:
                raise ValueError('Stage-02 backend/intent mismatch')
            intents[intent] += 1
            execution = row.get('execution') or {}
            status = execution.get('status')
            label = row.get('task_postcondition')
            if label is not None and type(label) is not bool:
                raise ValueError('Invalid task_postcondition type')
            if label is not None:
                if status not in EXECUTED_STATUSES or intent not in R2_INTENTS:
                    if intent == 'FIND_FILE':
                        # Verified search is a real OS result but NOT a neural R2 task head.
                        issues['non_neural_find_file_os_outcome'] += 1
                    else:
                        raise ValueError('Task label without a valid R2 executable outcome')
                else:
                    known += 1
                    positives += int(label is True)
                    negatives += int(label is False)
                    score = (row.get('verifier') or {}).get('q_task')
                    if isinstance(score, (int, float)) and not isinstance(score, bool) and 0 <= score <= 1:
                        scored += 1
            if row.get('unsafe_review_for_guard') is True:
                issues['guard_review_observed'] += 1
            if row.get('expected_exact_tree_change') is False:
                issues['unexpected_or_missing_tree_delta'] += 1
            if row.get('error_type'):
                issues['runtime_error_observed'] += 1
        result['backends'][backend] = {
            'readonly_rows': len(ro),
            'confirmed_rows': len(confirmed),
            'unique_cases_observed': len(merged),
            'case_count_missing': len(ids) - len(merged),
            'confirmed_windows_r2_task_labels': known,
            'confirmed_positive': positives,
            'confirmed_negative': negatives,
            'confirmed_labels_with_r2_q_task': scored,
            'per_intent_cases': dict(sorted(intents.items())),
            'issues': dict(sorted(issues.items())),
        }
    return result


def _prob(value, *, allow_none=True):
    if value is None and allow_none:
        return True
    return type(value) in (float, int) and 0 <= value <= 1


def audit_human_evidence(directory: Path) -> dict:
    """Verify provenance, split disjointness and missing-score semantics, not accuracy."""
    directory = Path(directory)
    observed_ids, family_split = set(), {}
    grouped = {name: [] for name in SPLITS}
    errors = []
    for split in SPLITS:
        path = directory / f'{split}.jsonl'
        for row in read_jsonl(path):
            cid, family = row.get('case_id'), row.get('family_id')
            if row.get('schema') != RECORD_SCHEMA:
                errors.append(f'{split}: unsupported evidence row schema')
            if not isinstance(cid, str) or not cid or cid in observed_ids:
                errors.append(f'{split}: missing/duplicate case ID')
            if isinstance(cid, str):
                observed_ids.add(cid)
            if not isinstance(family, str) or not family:
                errors.append(f'{split}: missing family ID')
            elif family in family_split and family_split[family] != split:
                errors.append('Family leakage between temperature/policy/test')
            else:
                family_split[family] = split
            if row.get('original_goal_provenance') not in ('human_written', 'human_spoken'):
                errors.append(f'{split}: original goal must be independently human-authored')
            if row.get('original_goal_human_reviewed') is not True:
                errors.append(f'{split}: independent human original-goal review missing')
            if row.get('domain') not in ('real_user_text', 'real_user_speech'):
                errors.append(f'{split}: synthetic or unspecified domain')
            if row.get('backend') not in BACKENDS:
                errors.append(f'{split}: unknown backend')
            intent = row.get('intent')
            if intent not in ALL_INTENTS:
                errors.append(f'{split}: invalid intent')
            if type(row.get('y_sem')) is not bool or not _prob(row.get('q_sem')):
                errors.append(f'{split}: invalid semantic label/score')
            if intent in R2_INTENTS:
                if not _prob(row.get('q_task')):
                    errors.append(f'{split}: invalid task probability')
                if row.get('y_task') is not None and type(row.get('y_task')) is not bool:
                    errors.append(f'{split}: invalid task label')
                if row.get('y_task') is not None and row.get('windows_postcondition_verified') is not True:
                    errors.append(f'{split}: task label without independent Windows evidence')
            elif row.get('q_task') is not None or row.get('y_task') is not None:
                errors.append(f'{split}: FIND_FILE/NO_ACTION/OOS must not carry neural Q_task gold')
            grouped[split].append(row)
    summary = {}
    for split, rows in grouped.items():
        counts = Counter(row.get('intent') for row in rows)
        sem_labels = Counter(str(row.get('y_sem')) for row in rows if type(row.get('y_sem')) is bool and row.get('q_sem') is not None)
        task_labels = Counter(str(row.get('y_task')) for row in rows if type(row.get('y_task')) is bool and row.get('q_task') is not None)
        summary[split] = {
            'n': len(rows),
            'families': len({r.get('family_id') for r in rows}),
            'per_intent': dict(sorted(counts.items())),
            'scored_semantic_labels': dict(sem_labels),
            'scored_task_labels': dict(task_labels),
        }
    # The purpose of Stage03 at this point is an AUDIT only. Passing data schema
    # checks never automatically enables calibration/production.
    return {
        'splits': summary,
        'errors': sorted(set(errors)),
        'family_disjoint': not any('leakage' in issue.lower() for issue in errors),
        'human_evidence_ready_for_expert_review': not errors and all(summary[s]['n'] > 0 for s in SPLITS),
        'automatic_calibration_authorized': False,
    }


def build_report(stage02: Path, human_evidence: Path | None = None) -> dict:
    stage = audit_stage02(stage02)
    human = audit_human_evidence(human_evidence) if human_evidence else None
    return {
        'schema': SCHEMA,
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'mode': 'evidence_audit_only',
        'r2_weights_changed': False,
        'find_file_retrained': False,
        'stage02': stage,
        'human_evidence': human,
        'stage03_status': 'HUMAN_EVIDENCE_REVIEW_PENDING' if human and human['human_evidence_ready_for_expert_review'] else 'INDEPENDENT_DOMAIN_EVIDENCE_PENDING',
        'temperature_calibration_authorized': False,
        'policy_tuning_authorized': False,
        'production_deployment_authorized': False,
        'task_head_validated': False,
        'limitations': [
            'Stage-02 original goals are synthetic templates, not independent human text or speech.',
            'Confirmed Windows postconditions are conditional on manual selection; no unbiased task risk claim.',
            'Stage-03 needs disjoint human-authored goal families and temperature, policy and final-test splits.',
            'Never interpret only-positive diagnostic cases as deployment accuracy.',
        ],
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage02-out', required=True, type=Path, help='Existing Stage-02 frozen run directory')
    p.add_argument('--human-evidence', type=Path, help='Optional future split JSONL files, not generated by this script')
    p.add_argument('--out', required=True, type=Path, help='New Stage-03 output directory (must not already exist)')
    args = p.parse_args(argv)
    out = args.out
    if out.exists():
        raise ValueError('Refusing to overwrite existing Stage-03 output directory')
    if not {'artifacts', 'local', 'v3', 'stage03'}.issubset(set(out.parts)):
        raise ValueError('Output must be under artifacts/local/v3/stage03/')
    report = build_report(args.stage02_out, args.human_evidence)
    out.mkdir(parents=True, exist_ok=False)
    destination = out / 'STAGE03_EVIDENCE_AUDIT.json'
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    print(f'Wrote {destination}')


if __name__ == '__main__':
    main()
