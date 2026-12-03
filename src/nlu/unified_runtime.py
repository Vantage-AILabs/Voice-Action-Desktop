"""Safe text-to-ActionProposal integration; does NOT execute desktop commands.

V2 supports four explicit modes: primary/fallback, Qwen-only, T36-only,
and read-only side-by-side comparison. Neither confidence scores nor output
from the research-only comparison authorize desktop actions.
"""
from __future__ import annotations

import json
import re
from time import perf_counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from src.resolver.er_runtime import Registry, Resolver

_SCHEMA = Path(__file__).resolve().parents[2] / 'configs' / 'nlu' / 'schema.json'
MODES = ('primary_fallback', 'qwen_only', 'distilbert_only', 'compare_no_execute')

# V3 daily product allows explicit model selection only. The legacy
# primary_fallback mode remains available to historical research/tests, but
# must never be the default or implicit desktop-app mode.
V3_DEFAULT_NLU_MODE = 'qwen_only'
V3_DAILY_MODES = ('qwen_only', 'distilbert_only', 'compare_no_execute')


def normalize_v3_daily_mode(mode: str | None) -> str:
    """Migrate legacy/unknown saved settings to Qwen-only (fail closed).

    No silent switch from Qwen to the DistilBERT parser is permitted in V3's
    daily Assistant; the user must explicitly select distilbert_only.
    """
    return mode if mode in V3_DAILY_MODES else V3_DEFAULT_NLU_MODE



class ParserBackend(Protocol):
    def predict(self, text: str) -> dict | str: ...


def _load_contract(schema_path: str | Path | None = None) -> tuple[set[str], dict[str, set[str]]]:
    path = Path(schema_path) if schema_path is not None else _SCHEMA
    data = json.loads(path.read_text(encoding='utf-8'))
    intents = set(data['labels']['intents'])
    roles = {intent: set(values) for intent, values in data['role_schema'].items()}
    if set(roles) != intents:
        raise ValueError('Intent roles do not match intent list')
    return intents, roles


def normalize_parser_output(raw: dict | str, text: str, *, schema_path=None) -> dict:
    """Validate one parser output. Only deterministic format normalization.

    Neither spelling nor meaning nor any entity name is repaired. DistilBERT
    may supply character offsets; they must match the original transcript.
    """
    intents, allowed_roles = _load_contract(schema_path)
    if not isinstance(text, str) or not text.strip():
        raise ValueError('Transcript must be nonempty')
    if isinstance(raw, str):
        value = raw.strip()
        fence = re.fullmatch(r'```(?:json)?\s*(.*?)\s*```', value, flags=re.DOTALL | re.IGNORECASE)
        if fence:
            value = fence.group(1).strip()
        try:
            raw = json.loads(value)
        except (ValueError, TypeError) as e:
            raise ValueError('Parser did not return valid JSON') from e
    if not isinstance(raw, dict) or set(raw) != {'intent', 'slots'}:
        raise ValueError('Parser result must contain only intent and slots')
    intent = raw['intent']
    if intent not in intents:
        raise ValueError('Unknown intent')
    slots = raw['slots']
    if isinstance(slots, dict):
        slots = [{'role': k.upper() if isinstance(k, str) else k, 'value': v} for k, v in slots.items()]
    if not isinstance(slots, list):
        raise ValueError('Slots must be list or role-value mapping')
    normalized = []
    seen_roles = set()
    for slot in slots:
        if not isinstance(slot, dict):
            raise ValueError('Slot must be object')
        if set(slot) not in ({'role', 'value'}, {'role', 'value', 'start', 'end'}):
            raise ValueError('Unknown/missing slot keys')
        role, value = slot['role'], slot['value']
        if not isinstance(role, str) or role not in allowed_roles[intent]:
            raise ValueError('Slot role incompatible with intent')
        if role in seen_roles:
            raise ValueError('Duplicate role')
        if not isinstance(value, str) or not value or value not in text:
            raise ValueError('Value is empty or not an exact transcript substring')
        if 'start' in slot:
            start, end = slot['start'], slot['end']
            if not isinstance(start, int) or isinstance(start, bool) or not isinstance(end, int) or isinstance(end, bool) or not (0 <= start < end <= len(text)) or text[start:end] != value:
                raise ValueError('Slot character offsets inconsistent')
        seen_roles.add(role)
        normalized.append({'role': role, 'value': value})
    if intent in {'NO_ACTION', 'OOS'} and normalized:
        raise ValueError('Nonaction intents cannot contain slots')
    return {'intent': intent, 'slots': normalized}


@dataclass
class UnifiedNLURuntime:
    """Use preloaded backends and the allowlisted registry. No OS I/O.

    Pass ``qwen`` for primary parser, ``distilbert`` as fallback.
    None means unavailable. If neither backend succeeds, fail closed.
    """
    resolver: Resolver
    qwen: ParserBackend | None = None
    distilbert: ParserBackend | None = None
    schema_path: str | Path | None = None
    resolution_method: str = 'lexical'
    mode: str = 'primary_fallback'

    def __post_init__(self):
        if self.resolution_method not in {'lexical', 'minilm'}:
            raise ValueError('Unsupported entity ranking method')
        if self.mode not in MODES:
            raise ValueError('Unknown NLU mode')
        _load_contract(self.schema_path)

    @classmethod
    def from_registry(cls, registry_json: str | Path, **kwargs):
        return cls(Resolver(Registry.load_json(registry_json)), **kwargs)

    def run(self, text: str, *, request_id: str) -> dict:
        if not isinstance(request_id, str) or not request_id.strip():
            raise ValueError('A nonempty request_id is required')
        if not isinstance(text, str) or not text.strip() or len(text) > 4096:
            raise ValueError('Transcript must be nonempty and at most 4096 characters')

        available = {'qwen_4b_qlora': self.qwen is not None,
                     'distilbert_t36': self.distilbert is not None}
        choices = {
            'primary_fallback': [('qwen_4b_qlora', self.qwen),
                                 ('distilbert_t36', self.distilbert)],
            'qwen_only': [('qwen_4b_qlora', self.qwen)],
            'distilbert_only': [('distilbert_t36', self.distilbert)],
            'compare_no_execute': [('qwen_4b_qlora', self.qwen),
                                   ('distilbert_t36', self.distilbert)],
        }[self.mode]
        attempts, errors, comparisons = [], [], []

        for name, backend in choices:
            if backend is None:
                attempts.append({'backend': name, 'status': 'not_loaded',
                                 'latency_ms': 0.0})
                continue
            started = perf_counter()
            try:
                canonical = normalize_parser_output(
                    backend.predict(text), text, schema_path=self.schema_path)
                proposal, evidence = self.resolver.resolve_action(
                    canonical, method=self.resolution_method, request_id=request_id,
                    expected_workspace_version=self.resolver.registry.workspace_version,
                )
                if proposal['resolution_status'] == 'invalid':
                    raise ValueError('Entity resolver rejected parser output')
                elapsed = round((perf_counter() - started) * 1000, 3)
                attempts.append({'backend': name, 'status': 'ok',
                                 'latency_ms': elapsed})
                if self.mode == 'compare_no_execute':
                    # Comparison is strictly observational: never select a proposal
                    # and never make one available to DesktopService's executor.
                    comparisons.append({'backend': name, 'nlu': canonical,
                                        'action_proposal': proposal,
                                        'resolver_evidence': evidence})
                    continue
                location_needed = (canonical['intent'] == 'CREATE_FOLDER'
                                   and proposal['arguments']['destination_id'] is None)
                next_step = ('verifier_required'
                             if proposal['resolution_status'] == 'complete'
                             else proposal['resolution_status'])
                if location_needed and proposal['resolution_status'] == 'complete':
                    next_step = 'location_policy_or_confirmation_required'
                elif canonical['intent'] in {'NO_ACTION', 'OOS'}:
                    next_step = 'no_execution'
                return {
                    'schema_version': '0.1', 'request_id': request_id,
                    'text': text, 'mode': self.mode, 'backend': name,
                    'backend_availability': available, 'backend_attempts': attempts,
                    'nlu': canonical, 'action_proposal': proposal,
                    'resolver_evidence': evidence, 'next_step': next_step,
                    'execution_authorized': False,
                    'fallback_used': self.mode == 'primary_fallback' and name == 'distilbert_t36',
                    'previous_backend_errors': errors,
                }
            except Exception as exc:
                # Error *types* only; do not leak exception text containing paths.
                error_type = type(exc).__name__
                errors.append({'backend': name, 'error_type': error_type})
                attempts.append({'backend': name, 'status': 'error',
                                 'error_type': error_type,
                                 'latency_ms': round((perf_counter()-started)*1000, 3)})

        result = {
            'schema_version': '0.1', 'request_id': request_id,
            'text': text, 'mode': self.mode, 'backend': None,
            'backend_availability': available, 'backend_attempts': attempts,
            'nlu': None, 'action_proposal': None, 'resolver_evidence': None,
            'next_step': 'nlu_unavailable',
            'execution_authorized': False, 'fallback_used': False,
            'previous_backend_errors': errors,
        }
        if self.mode == 'compare_no_execute':
            result['next_step'] = 'comparison_only_no_execution'
            result['comparison'] = comparisons
        return result
