"""V3.3 read-only dual-head adapter for the existing DesktopDryRun protocol.

Inputs MUST originate from the same bound DesktopDryRun call. The model's
calibrated scores are synthetic-research diagnostics, never Windows authority.
V3.1 checkpoints are not changed; all disk and OS side effects are absent.
"""
from __future__ import annotations
from dataclasses import asdict, dataclass, field, is_dataclass
from hashlib import sha256
import json
import math
from pathlib import Path
from typing import Any

from .v32_guard import validate_registry_proof, fingerprint

FEATURE_NAMES = (
    'asr_avg_logprob', 'asr_no_speech_prob', 'asr_min_predicted_critical_word_prob',
    'nlu_intent_prob', 'nlu_intent_margin', 'nlu_min_slot_confidence',
    'entity_top_score', 'entity_margin', 'entity_candidate_count',
    'source_exists', 'destination_exists', 'is_mutation',
)
REQUIRED = {
    'OPEN_APP': {'app_id': 'APP'},
    'CREATE_FOLDER': {'new_name': 'NEW_NAME', 'destination_id': 'DESTINATION'},
    'COPY_FILE': {'source_id': 'SOURCE', 'destination_id': 'DESTINATION'},
    'MOVE_FILE': {'source_id': 'SOURCE', 'destination_id': 'DESTINATION'},
    'RENAME_FILE': {'source_id': 'SOURCE', 'new_name': 'NEW_NAME'},
}
ENTITY_FIELDS = {'app_id': 'app', 'source_id': 'file', 'destination_id': 'folder'}
MUTATIONS = {'CREATE_FOLDER', 'COPY_FILE', 'MOVE_FILE', 'RENAME_FILE'}


def data(x: Any) -> dict:
    if isinstance(x, dict):
        return x
    if is_dataclass(x):
        return asdict(x)
    if hasattr(x, '__dict__'):
        return vars(x)
    raise TypeError('Expected typed contract dataclass or mapping')


def positive_finite(v: Any) -> bool:
    return type(v) in (int, float) and math.isfinite(v) and v > 0


def pack_features(evidence: dict) -> tuple[list[float], list[bool]]:
    if not isinstance(evidence, dict) or set(evidence) - set(FEATURE_NAMES):
        raise ValueError('Unknown/invalid numeric verifier feature')
    vals, missing = [], []
    for name in FEATURE_NAMES:
        value = evidence.get(name)
        if value is not None and (type(value) not in (int, float, bool) or not math.isfinite(value)):
            raise ValueError('Invalid numeric verifier feature: ' + name)
        vals.append(float(value) if value is not None else 0.)
        missing.append(value is None)
    return vals + [float(x) for x in missing], missing


def sigmoid(logit: float) -> float:
    if not math.isfinite(logit):
        raise ValueError('Nonfinite verifier output')
    if logit >= 0:
        return 1. / (1. + math.exp(-logit))
    v = math.exp(logit)
    return v / (1. + v)


def registry_id(registry: Any) -> str:
    """Match DesktopDryRun._resolver_id canonicalization exactly."""
    r = as_registry(registry)
    payload = json.dumps({'workspace_version': r['workspace_version'], 'entities': r['entities']},
                         sort_keys=True, ensure_ascii=False, separators=(',', ':'))
    return 'er-v1:' + sha256(payload.encode('utf-8')).hexdigest()[:20]


def as_registry(registry: Any) -> dict:
    if isinstance(registry, dict):
        return registry
    return {'workspace_version': registry.workspace_version, 'entities': registry.records}


@dataclass(frozen=True)
class VirtualInventory:
    """Explicit synthetic snapshot; NOT a filesystem or application preflight.

    Only a fixture creator, not untrusted model output, may construct this object.
    """
    workspace_version: str
    existing_entity_ids: frozenset[str]

    @classmethod
    def for_test(cls, workspace_version: str, ids: list[str]):
        return cls(workspace_version, frozenset(ids))

    def check(self, proposal: dict, registry: dict) -> tuple[str, str, dict]:
        if self.workspace_version != proposal['workspace_version'] or registry['workspace_version'] != self.workspace_version:
            return 'blocked', 'virtual_workspace_version_mismatch', {}
        features = {}
        for f in ('app_id', 'source_id', 'destination_id'):
            value = proposal['arguments'].get(f)
            if value is not None and value not in self.existing_entity_ids:
                return 'blocked', 'virtual_entity_absent', {}
        if proposal['arguments'].get('source_id') is not None:
            features['source_exists'] = 1.0
        if proposal['arguments'].get('destination_id') is not None:
            features['destination_exists'] = 1.0
        return 'pass', 'virtual_inventory_match_not_os_evidence', features


@dataclass
class ResearchScore:
    """Mirrors the existing src.shared.contracts.VerifierResult for asdict()."""
    request_id: str
    proposal_fingerprint: str
    feature_schema_version: str
    producer_config_ids: dict
    semantic_logit: float | None = None
    task_logit: float | None = None
    q_sem: float | None = None
    q_task: float | None = None
    task_head_validated: bool = False  # legacy: deployment-grade validation, NOT power switch
    task_head_enabled: bool = False
    task_head_synthetic_evaluated: bool = False
    validation_scope: str = "none"
    missing_mask: list[bool] = field(default_factory=lambda: [True] * 12)
    model_id: str = ''
    calibration_id: str = ''
    status: str = 'unscored'


class DualHeadResearchScorer:
    """Plugs into `DesktopDryRun(verifier=scorer)`; always fail closed.

    Without an explicit virtual inventory, q_task stays null. A registry exact
    alias is never treated as proof the file currently exists on Windows.
    """

    def __init__(self, *, registry: Any, model: Any, tokenizer: Any, calibration: dict,
                 base_sha256: str, overlay_sha256: str, device: str = 'cpu',
                 virtual_inventory: VirtualInventory | None = None,
                 calibration_id: str = 'synthetic-v3.1'):
        self.registry = registry
        self.model, self.tokenizer = model, tokenizer
        self.calibration = calibration
        self.base_sha256 = base_sha256
        self.overlay_sha256 = overlay_sha256
        self.device = device
        self.virtual_inventory = virtual_inventory
        self.calibration_id = calibration_id
        if calibration.get('deployment_validated') is not False:
            raise ValueError('Expected explicitly non-deployable V3.1 profile')
        if calibration.get('base_sha256') != base_sha256 or calibration.get('task_overlay_sha256') != overlay_sha256:
            raise ValueError('Model/calibration lineage mismatch')
        if calibration.get('fit_split') != 'temperature_calibration':
            raise ValueError('Unexpected calibration split')
        ts = calibration.get('temperatures', {})
        if not all(positive_finite(ts.get(x)) for x in ('semantic', 'task_conditional_on_pass')):
            raise ValueError('Missing or invalid temperature')
        if virtual_inventory is not None and not isinstance(virtual_inventory, VirtualInventory):
            raise TypeError('Only an explicit VirtualInventory fixture is accepted')
        if hasattr(model, 'eval'):
            model.eval()

    @classmethod
    def from_release(cls, *, checkpoint_dir: str | Path, overlay_path: str | Path,
                     calibration_path: str | Path, registry: Any,
                     device: str = 'cpu', virtual_inventory: VirtualInventory | None = None,
                     expected_base_sha256: str,
                     expected_overlay_sha256: str):
        """Load actual DistilBERT role-blend + V3.1 overlay (no training).

        This is the only method requiring transformers/safetensors/torch and the
        original project's `src.verifier.model`. SHA mismatches are fatal.
        """
        import torch
        from safetensors.torch import load_file
        from transformers import AutoConfig, AutoModel, AutoTokenizer
        try:
            from src.verifier.model import Verifier
            from src.verifier.features import FEATURE_NAMES as REPO_NAMES
            if tuple(REPO_NAMES) != FEATURE_NAMES:
                raise ValueError('Feature schema/order drift')
        except ModuleNotFoundError as exc:
            if not (exc.name == 'src' or exc.name.startswith('src.')):
                raise
            # Standalone Colab smoke mode: architecture copied from the repo.
            # The official repo integration uses the branch above.
            from .compat_model import Verifier
        checkpoint_dir = Path(checkpoint_dir)
        weights = checkpoint_dir / 'model.safetensors'
        overlay_path, calibration_path = Path(overlay_path), Path(calibration_path)
        for file, checksum in ((weights, expected_base_sha256), (overlay_path, expected_overlay_sha256)):
            if sha256(file.read_bytes()).hexdigest() != checksum:
                raise ValueError('Checkpoint/overlay checksum mismatch: ' + str(file))
        cal_payload = calibration_path.read_bytes()
        calibration = json.loads(cal_payload)
        if calibration.get('q_task_is_synthetic_profile_only') is not True:
            raise ValueError('Unknown calibration profile')
        config = AutoConfig.from_pretrained(checkpoint_dir / 'encoder_config', local_files_only=True)
        tokenizer = AutoTokenizer.from_pretrained(checkpoint_dir / 'tokenizer', local_files_only=True)
        model = Verifier(AutoModel.from_config(config))
        model.load_state_dict(load_file(weights, device='cpu'), strict=True)
        overlay = load_file(overlay_path, device='cpu')
        expected = {x for x in model.state_dict() if x.startswith(('numeric_projection.', 'task_head.'))}
        if set(overlay) != expected:
            raise ValueError('V3.1 overlay has missing/extra tensors')
        state = model.state_dict()
        state.update(overlay)
        model.load_state_dict(state, strict=True)
        model.to(device).eval()
        return cls(registry=registry, model=model, tokenizer=tokenizer, calibration=calibration,
                   base_sha256=expected_base_sha256, overlay_sha256=expected_overlay_sha256,
                   device=device, virtual_inventory=virtual_inventory,
                   calibration_id='sha256:' + sha256(cal_payload).hexdigest())

    def score(self, asr: Any, parse: Any, proposal: Any, resolution_evidence: dict,
              *, resolver_config_id: str) -> ResearchScore:
        import torch
        try:
            pd, ad, nd = data(proposal), data(asr), data(parse)
            rid = pd.get('request_id', '')
            fp = fingerprint(pd)
        except (TypeError, ValueError, AttributeError):
            return ResearchScore('', '', '0.1', {}, status='invalid_contract')
        result = ResearchScore(rid, fp, '0.1', {
            'asr': ad.get('asr_producer', ''), 'nlu': nd.get('parser_producer', ''),
            'resolver': resolver_config_id,
        }, model_id='sha256:' + self.base_sha256 + '+overlay:' + self.overlay_sha256,
            calibration_id=self.calibration_id)
        try:
            if (ad.get('schema_version') != '0.1' or nd.get('schema_version') != '0.1'
                    or not rid or rid != ad.get('request_id') or rid != nd.get('request_id')
                    or pd.get('intent') != nd.get('intent') or ad.get('status') != 'ok'
                    or nd.get('status') != 'ok'
                    or not isinstance(ad.get('recognized_text'), str)
                    or not ad['recognized_text'].strip()
                    or ad['recognized_text'] != nd.get('recognized_text')
                    or not all(result.producer_config_ids.values())
                    or registry_id(self.registry) != resolver_config_id):
                result.status = 'identity_or_producer_mismatch'
                return result
            proof = validate_registry_proof(pd, resolution_evidence, as_registry(self.registry),
                            expected_request_id=rid, expected_fingerprint=fp,
                            expected_workspace_version=as_registry(self.registry)['workspace_version'])
            if proof['state'] != 'registry_verified':
                result.status = 'evidence_' + proof['state']
                return result
            intent = pd['intent']
            spans = sorted([data(x) for x in nd['slot_spans']], key=lambda s: s['start'])
            roles = REQUIRED[intent]
            if len(spans) != len(roles):
                result.status = 'span_count_mismatch'
                return result
            seen, previous_end = set(), 0
            slots = []
            for span in spans:
                slot_type, start, end, value = span['slot_type'], span['start'], span['end'], span['value']
                if (type(start) is not int or type(end) is not int
                        or start < previous_end or not start < end <= len(ad['recognized_text'])
                        or ad['recognized_text'][start:end] != value
                        or slot_type in seen or slot_type not in roles.values()):
                    result.status = 'invalid_slot_span'
                    return result
                seen.add(slot_type)
                previous_end = end
                fieldname = next(f for f, role in roles.items() if role == slot_type)
                if fieldname in {'new_name', 'query'}:
                    expected_value = value
                    if intent == 'RENAME_FILE':
                        try:
                            from src.shared.rename_target import canonical_rename_target
                        except ModuleNotFoundError as exc:
                            if not (exc.name == 'src' or exc.name.startswith('src.')):
                                raise
                            import re
                            def canonical_rename_target(v):
                                return re.sub(r'\s+dot\s+(pdf)\Z', r'.\1', v, flags=re.IGNORECASE)
                        expected_value = canonical_rename_target(value)
                    if pd['arguments'][fieldname] != expected_value:
                        result.status = 'slot_argument_mismatch'
                        return result
                else:
                    lookups = [x for x in resolution_evidence.get('entity_lookups', []) if x.get('field') == fieldname]
                    if len(lookups) != 1 or lookups[0].get('mention') != value:
                        result.status = 'span_resolver_mismatch'
                        return result
                slots.append({'slot_type': slot_type, 'value': value})
            if set(seen) != set(roles.values()):
                result.status = 'missing_required_span'
                return result
            features = {
                'asr_avg_logprob': ad.get('avg_logprob'),
                'asr_no_speech_prob': ad.get('no_speech_prob'),
                'asr_min_predicted_critical_word_prob': ad.get('critical_word_confidence'),
                'is_mutation': float(intent in MUTATIONS),
            }
            prob = nd.get('intent_probabilities') or {}
            if prob and intent in prob:
                features['nlu_intent_prob'] = prob[intent]
                rest = [v for k, v in prob.items() if k != intent and type(v) in (int, float)]
                if rest:
                    features['nlu_intent_margin'] = prob[intent] - max(rest)
            confidences = [x.get('confidence') for x in spans]
            if confidences and all(type(x) in (int, float) for x in confidences):
                features['nlu_min_slot_confidence'] = min(confidences)
            aggregation = resolution_evidence.get('feature_aggregation', {})
            if isinstance(aggregation, dict):
                for a, b in [('entity_top_score', 'entity_top_score'),
                             ('entity_margin', 'entity_margin'),
                             ('entity_candidate_count', 'largest_candidate_count')]:
                    if aggregation.get(b) is not None:
                        features[a] = aggregation[b]
            if self.virtual_inventory is None:
                gate_status, gate_reason, virtual_features = 'unknown', 'real_os_evidence_missing', {}
            else:
                gate_status, gate_reason, virtual_features = self.virtual_inventory.check(pd, as_registry(self.registry))
            features.update(virtual_features)
            if self.virtual_inventory is not None and gate_status == 'pass':
                # V3.1's Task Head was fitted on a *binary toy-inventory proxy*,
                # not real resolver top-k counts or lexical similarity scores.
                # Preserve that synthetic-only feature distribution exactly.
                features = {'is_mutation': float(intent in MUTATIONS),
                            'entity_candidate_count': 1.0,
                            **virtual_features}
            packed, miss = pack_features(features)
            result.missing_mask = miss
            if gate_status == 'blocked':
                result.status = 'virtual_gate_blocked'
                return result
            serialized = 'Desktop proposal: ' + json.dumps({'intent': intent, 'slots': slots},
                                                            ensure_ascii=False, sort_keys=True)
            encoded = self.tokenizer(ad['recognized_text'], serialized, truncation=False, return_tensors='pt')
            if encoded['input_ids'].shape[1] > 512:
                result.status = 'too_many_tokens'
                return result
            inputs = encoded.to(self.device) if hasattr(encoded, 'to') else {
                k: v.to(self.device) for k, v in encoded.items()}
            with torch.inference_mode():
                sem, task = self.model(inputs['input_ids'], inputs['attention_mask'],
                                       torch.tensor([packed], device=self.device, dtype=torch.float32))
            semlogit, tasklogit = float(sem.item()), float(task.item())
            result.semantic_logit = semlogit
            result.q_sem = sigmoid(semlogit / self.calibration['temperatures']['semantic'])
            if gate_status == 'pass':
                result.task_logit = tasklogit
                result.q_task = sigmoid(tasklogit / self.calibration['temperatures']['task_conditional_on_pass'])
                result.status = 'research_dual_calibrated'
            else:
                result.status = 'research_semantic_only_missing_os_evidence'
            return result
        except (KeyError, TypeError, ValueError, IndexError, OverflowError, RuntimeError) as exc:
            # Do not leak a partial confidence after a contract/model exception.
            result.status = 'scoring_error_' + type(exc).__name__
            result.semantic_logit = result.task_logit = result.q_sem = result.q_task = None
            return result
