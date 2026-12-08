"""Explicit local release loading, independent inspection, no training or downloads."""
from __future__ import annotations
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import uuid

from .gpu_runtime import QwenRuntimeError, require_qwen_cuda

R2_SHA = '7332cb41790fa7baa93289855d2c35d939c5fad36f806b0096a06758da8f7732'
BASE_SHA = '531e3fdb4d8628c4c133abec3985b3ee61a7bef147c68350f552a544df73376e'
OVERLAY_SHA = '7d757eed618dd7c6cbd603b0fb16dfe33e2a9ae492f30f07ce1659eba5f8cbf0'
COMPONENTS = ('whisper', 'qwen', 'distilbert', 'verifier')


DEVICE_OPTIONS = {'qwen': ('cuda',), 'whisper': ('cpu',),
                  'distilbert': ('cpu',), 'verifier': ('cpu',)}


def validate_spec(component, spec):
    if component not in COMPONENTS:
        raise ValueError('Unknown model component')
    device = spec.get('device', 'cuda' if component == 'qwen' else 'cpu')
    if device not in DEVICE_OPTIONS[component]:
        raise ValueError(component+' supports device: '+', '.join(DEVICE_OPTIONS[component]))
    return device


class Models:
    def __init__(self):
        self.loaded = {}
        self.errors = {}
        self.specs = {}

    def unload(self, component=None):
        import gc
        if component is None:
            self.loaded.clear()
        else:
            self.loaded.pop(component, None)
        gc.collect()
        import sys
        torch = sys.modules.get('torch')
        if torch is not None and torch.cuda.is_initialized():
            torch.cuda.empty_cache()

    def load(self, component, spec):
        self.unload(component)
        self.specs[component] = dict(spec)
        try:
            device = validate_spec(component, spec)
            root = Path(spec['path']).expanduser().resolve(strict=True)
            if component == 'qwen':
                if not inspect_release(component, spec)['ready_to_load']:
                    raise QwenRuntimeError('missing_weights', 'Qwen adapter or local base files are incomplete.')
                require_qwen_cuda()
                from src.nlu.model_backends import Qwen4BQLoRABackend
                # This app always opts into local-only loading. Preparing public
                # base weights is a separate explicit setup step.
                model = Qwen4BQLoRABackend(root, local_files_only=True, base_model_dir=spec.get('base_path') or None)
            elif component == 'distilbert':
                from src.nlu.model_backends import DistilBERTT36Backend
                model = DistilBERTT36Backend(root, device=device)
            elif component == 'whisper':
                from faster_whisper import WhisperModel
                if not (root/'model.bin').is_file():
                    raise ValueError('Choose an extracted CTranslate2 Whisper release')
                metadata_file = root/'export-metadata.json'
                if metadata_file.is_file():
                    metadata = json.loads(metadata_file.read_text(encoding='utf-8'))
                    hashes = metadata.get('model_files', {})
                    if not {'model.bin', 'config.json'} <= set(hashes):
                        raise ValueError('Incomplete Whisper export manifest')
                    for filename, expected in hashes.items():
                        file = root/filename
                        if Path(filename).is_absolute() or '..' in Path(filename).parts or not file.resolve().is_relative_to(root):
                            raise ValueError('Unsafe Whisper manifest path')
                        from .workspace import digest
                        if digest(file) != expected:
                            raise ValueError('Whisper export hash mismatch: '+filename)
                    self.specs[component]['export_metadata'] = metadata
                model = WhisperModel(str(root), device=device,
                                     compute_type='int8' if device == 'cpu' else 'float16',
                                     local_files_only=True)
            elif component == 'verifier':
                # Validate and remember paths here; registry-bound scorer is built
                # per command so its evidence always uses the current registry.
                from src.integration.v33.dual_head import DualHeadResearchScorer
                from src.resolver.er_runtime import Registry
                registry = Registry([{'entity_id': 'lab', 'entity_type': 'app', 'name': 'Lab'}], 'lab')
                model = self.scorer(registry, spec)
            else:
                raise ValueError('Unknown component')
            self.loaded[component] = model
            self.errors.pop(component, None)
            return {'component': component, 'status': 'loaded', 'path': str(root), 'device': device}
        except Exception as exc:
            category = getattr(exc, 'category', type(exc).__name__)
            if component == 'qwen' and not isinstance(exc, QwenRuntimeError):
                if isinstance(exc, FileNotFoundError) or type(exc).__name__ == 'LocalEntryNotFoundError':
                    category = 'missing_weights'
                elif isinstance(exc, (ImportError, OSError)):
                    category = 'incompatible_runtime'
                else:
                    category = 'model_load_failed'
            self.errors[component] = category + ': ' + str(exc)
            raise

    def scorer(self, registry, spec=None):
        from src.integration.v33.dual_head import DualHeadResearchScorer
        spec = spec or self.specs['verifier']
        # A fully trained V3 Colab checkpoint has both heads IN THE SAME file.
        # Keep old V3.1 base+overlay support for existing saved app installs.
        loaded = self.loaded.get('verifier')
        if loaded is not None:
            if hasattr(loaded, 'with_registry'):
                return loaded.with_registry(registry)
            return DualHeadResearchScorer(registry=registry, model=loaded.model,
                tokenizer=loaded.tokenizer, calibration=loaded.calibration,
                base_sha256=loaded.base_sha256, overlay_sha256=loaded.overlay_sha256,
                calibration_id=loaded.calibration_id, device=loaded.device)
        if spec.get('bundle_managed') and not (Path(spec['path'])/'FINAL_REPORT.json').is_file():
            raise ValueError('Bundled Verifier R2 report is missing')
        if (Path(spec['path'])/'FINAL_REPORT.json').is_file():
            from src.verifier.full_research_runtime import FullDualHeadResearchScorer
            scorer = FullDualHeadResearchScorer.from_release(
                checkpoint_dir=spec['path'], registry=registry, device=spec.get('device', 'cpu'))
            if spec.get('bundle_managed') and scorer.model_id != 'sha256:' + R2_SHA:
                raise ValueError('Bundled Verifier does not match the validated R2 checkpoint')
            return scorer
        return DualHeadResearchScorer.from_release(checkpoint_dir=spec['path'],
            overlay_path=spec['overlay'], calibration_path=spec['calibration'], registry=registry,
            device=spec.get('device', 'cpu'), expected_base_sha256=BASE_SHA,
            expected_overlay_sha256=OVERLAY_SHA)

    def transcribe(self, audio, *, duration):
        from src.shared.contracts import ASRResult
        settings = dict(language='en', task='transcribe', beam_size=1, temperature=0.0,
                        vad_filter=False, word_timestamps=False, condition_on_previous_text=False,
                        without_timestamps=True, max_new_tokens=128, suppress_blank=True,
                        compression_ratio_threshold=None, log_prob_threshold=None, no_speech_threshold=None)
        metadata = self.specs['whisper'].get('export_metadata')
        if metadata:
            settings['suppress_tokens'] = metadata['decoding']['suppress_tokens']
        segments, _ = self.loaded['whisper'].transcribe(audio, **settings)
        rows = list(segments)
        text = ' '.join(s.text.strip() for s in rows).strip()
        producer = 'whisper-local:'+hashlib.sha256(json.dumps({'spec': self.specs['whisper'], 'decoding': settings}, sort_keys=True).encode()).hexdigest()[:24]
        return ASRResult('0.1', uuid.uuid4().hex, text, 'ok' if text else 'no_speech',
                         producer, duration, avg_logprob=min((s.avg_logprob for s in rows), default=None),
                         no_speech_prob=max((s.no_speech_prob for s in rows), default=None))

    def check(self, component, text):
        if component in {'qwen', 'distilbert'}:
            return self.loaded[component].predict(text)
        if component == 'verifier':
            return {'status': 'loaded',
                    'model_id': getattr(self.loaded[component], 'model_id',
                                        self.loaded[component].base_sha256),
                    'next': 'Run a grounded command in Model Lab; both-head scores remain synthetic research only.'}
        return {'status': 'loaded', 'next': 'Record a microphone check in Model Lab'}


def inspect_release(component, spec):
    device = validate_spec(component,spec)
    root = Path(spec['path']).expanduser().resolve(strict=True)
    required = {'qwen': ['adapter_config.json', 'adapter_model.safetensors', 'tokenizer_config.json', 'tokenizer.json'],
                'whisper': ['model.bin', 'config.json'],
                'distilbert': ['portable_inference.py', 'model/model.pt'],
                'verifier': ['model.safetensors', 'encoder_config/config.json', 'tokenizer/tokenizer_config.json']}[component]
    files = {name: {'exists': (root/name).is_file(),
                    'bytes': (root/name).stat().st_size if (root/name).is_file() else None} for name in required}
    if component == 'qwen' and spec.get('base_path'):
        base = Path(spec['base_path'])
        index = base / 'model.safetensors.index.json'
        weights = (base / 'model.safetensors').is_file()
        if not weights and index.is_file():
            shards = set(json.loads(index.read_text(encoding='utf-8'))['weight_map'].values())
            weights = bool(shards) and all(Path(name).name == name and (base/name).is_file() for name in shards)
        files['base_config'] = {'exists': (base/'config.json').is_file()}
        files['base_weights'] = {'exists': weights}
    if component == 'verifier' and (root/'FINAL_REPORT.json').is_file():
        from src.verifier.full_research_runtime import inspect_full_release
        details = inspect_full_release(root)
        return {'component': component, 'root': str(root), 'files': files,
                'ready_to_load': all(x['exists'] for x in files.values()),
                'training_enabled': False, 'device': device, 'loaded': False,
                'model_sha256': details['checkpoint_sha256'],
                'research_dual_head': True, 'task_head_validated': False,
                'note': 'FULL Q_sem and Q_task research checkpoint; no overlay needed. '
                        'Synthetic probabilities do not authorize Windows execution.'}
    if component == 'verifier':
        for name in ('overlay', 'calibration'):
            path = Path(spec.get(name, ''))
            files[name] = {'exists': path.is_file()}
    return {'component': component, 'root': str(root), 'files': files,
            'ready_to_load': all(x['exists'] for x in files.values()),
            'training_enabled': False, 'device': device, 'loaded': False,
            'note': 'File inspection only; inference and Qwen base availability are checked at load time.'}
