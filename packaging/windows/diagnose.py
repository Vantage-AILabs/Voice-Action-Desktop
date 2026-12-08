"""Read-only readiness checks; reports locally, never downloads/executes actions."""
from __future__ import annotations
import importlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import struct
import sys
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def inspect_system(root=ROOT):
    checks = []
    warnings = []
    def add(name, ok, detail):
        checks.append({'name': name, 'passed': bool(ok), 'detail': detail})
    add('windows', sys.platform == 'win32', platform.platform())
    add('python', sys.version_info[:2] == (3, 11) and struct.calcsize('P') == 8, sys.version)
    from src.desktop_app.gpu_runtime import nvidia_diagnostics
    versions = nvidia_diagnostics()
    for module, package in [('PySide6.QtWidgets','PySide6-Essentials'), ('numpy','numpy'), ('jsonschema','jsonschema'),
                            ('rapidfuzz','rapidfuzz'), ('torch','torch'), ('transformers','transformers'),
                            ('peft','peft'), ('accelerate','accelerate'), ('safetensors','safetensors'),
                            ('sounddevice','sounddevice'), ('faster_whisper','faster-whisper')]:
        try:
            importlib.import_module(module)
            version = importlib.metadata.version(package) if package else 'Python standard library'
            versions[module] = version
            add(module, True, version)
        except Exception as exc:
            add(module, False, type(exc).__name__+': '+str(exc))
    try:
        import torch
        cuda = bool(torch.cuda.is_available())
        versions['cuda_runtime'] = torch.version.cuda
        versions['gpu'] = torch.cuda.get_device_name(0) if cuda else None
        if not cuda:
            warnings.append('Qwen primary unavailable: CUDA GPU not accessible. T36 can run on CPU.')
    except Exception:
        cuda = False
    try:
        import bitsandbytes
        versions['bitsandbytes'] = importlib.metadata.version('bitsandbytes')
    except Exception as exc:
        warnings.append('Qwen 4-bit dependency unavailable: '+type(exc).__name__+': '+str(exc))
    try:
        import sounddevice as sd
        devices = [d['name'] for d in sd.query_devices() if d.get('max_input_channels', 0) > 0]
        if not devices:
            warnings.append('No microphone input found. Text input remains available.')
    except Exception as exc:
        devices = []
        warnings.append('Microphone enumeration failed: '+str(exc))
    for name in ('configs/nlu/schema.json', 'schemas/action_proposal.schema.json'):
        try:
            json.loads((Path(root)/name).read_text(encoding='utf-8'))
            add(name, True, 'readable JSON')
        except Exception as exc:
            add(name, False, str(exc))
    selected = {}
    config_path = Path(os.environ.get('LOCALAPPDATA',Path.home()))/'VoiceActionAssistant'/'desktop-config.json'
    if config_path.is_file():
        try:
            from src.desktop_app.models import inspect_release
            config = json.loads(config_path.read_text(encoding='utf-8'))
            for name, spec in config.get('models',{}).items():
                try:
                    selected[name] = inspect_release(name,spec)
                except Exception as exc:
                    selected[name] = {'ready_to_load':False, 'error':str(exc)}
        except Exception as exc:
            warnings.append('Cannot inspect selected model configuration: '+str(exc))
    else:
        warnings.append('First setup: choose local releases in Model Lab; approve apps and roots in Approvals.')
    return {'created_at':datetime.now(timezone.utc).isoformat(), 'execution_authorized':False,
            'ready_for_app_import':all(c['passed'] for c in checks),
            'cuda_available':cuda, 'versions':versions, 'checks':checks, 'warnings':warnings,
            'microphones':devices, 'selected_releases':selected,
            'live_model_inference_tested':False, 'windows_actions_tested':False}


def main():
    report = inspect_system()
    folder = Path(os.environ.get('LOCALAPPDATA',Path.home()))/'VoiceActionAssistant'/'logs'
    folder.mkdir(parents=True,exist_ok=True)
    dest = folder/'readiness.json'
    dest.write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print(json.dumps(report,indent=2,ensure_ascii=False))
    print('Local readiness report:',dest)
    return 0 if report['ready_for_app_import'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
