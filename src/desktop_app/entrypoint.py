"""Windowed entry point with persistent Qt startup and error logging."""
from __future__ import annotations
import faulthandler
import json
import os
from pathlib import Path
import sys
import traceback


def configure_bundled_models(settings_path, models_root, *, qwen_models_root=None):
    """Fill unconfigured model slots from the Windows bundle without downloads."""
    if not models_root.is_dir():
        return

    from .models import R2_SHA, inspect_release
    from src.integration.windows_apps import build_registry, save_registry

    if settings_path.is_file():
        config = json.loads(settings_path.read_text(encoding='utf-8-sig'))
    else:
        config = {'roots': [], 'apps': build_registry([]), 'models': {}}

    models = config.setdefault('models', {})
    changed = False
    markers = {'whisper': 'model.bin', 'distilbert': 'model/model.pt',
               'verifier': 'model.safetensors', 'qwen': 'adapter_model.safetensors'}
    for component, marker in markers.items():
        previous = models.get(component) or {}
        if previous.get('path'):
            old = Path(previous['path']).expanduser()
            legacy = Path(os.environ.get('LOCALAPPDATA', Path.home())) / 'VAA' / 'models' / component
            if not (previous.get('bundle_managed') is True or old == legacy):
                continue
            base_ok = component != 'qwen' or (Path(previous.get('base_path') or '') / 'config.json').is_file()
            if (old / marker).is_file() and base_ok:
                continue
        component_root = qwen_models_root if component == "qwen" and qwen_models_root is not None else models_root
        folder = component_root / component
        if not folder.is_dir():
            continue
        spec = {'path': str(folder), 'device': 'cpu', 'bundle_managed': True}
        if component == 'qwen':
            spec.update(path=str(folder / 'adapter'), base_path=str(folder / 'base'), device='cuda')

        try:
            details = inspect_release(component, spec)
        except (OSError, ValueError, KeyError) as exc:
            print(f'Bundled {component}: {exc}')
            continue

        if component == 'verifier' and details.get('model_sha256') != R2_SHA:
            print('Bundled Verifier did not match the validated R2 checkpoint')
            continue
        if not details['ready_to_load']:
            missing = [name for name, info in details['files'].items() if not info['exists']]
            print(f'Bundled {component}: missing {", ".join(missing)}')
            continue

        models[component] = spec
        changed = True

    if changed:
        config.setdefault('nlu_mode', 'distilbert_only')
        save_registry(config, settings_path)


def main(*, qwen_models_root=None):
    folder = (Path(os.environ['VAA_RELEASE_STATE']) if os.environ.get('VAA_RELEASE_STATE') else Path(os.environ.get('LOCALAPPDATA', Path.home()))/'VoiceActionAssistant')/'logs'
    folder.mkdir(parents=True, exist_ok=True)
    log = (folder/'desktop.log').open('a', encoding='utf-8', buffering=1)
    sys.stdout = sys.stderr = log
    faulthandler.enable(log)
    try:
        from datetime import datetime
        print('\nStarting desktop app:', datetime.now().isoformat())
        from PySide6.QtWidgets import QApplication, QMessageBox
        from .customer_window import CustomerWindow

        app = QApplication(sys.argv)
        app.setApplicationName('Voice Action')
        app.setStyle('Fusion')

        def report(kind, value, tb):
            traceback.print_exception(kind, value, tb, file=log)
            QMessageBox.critical(None, 'Voice Action', str(value)+'\n\nLog: '+str(folder/'desktop.log'))

        sys.excepthook = report
        settings_path = folder.parent / 'desktop-config.json'
        models_root = Path(__file__).resolve().parents[2] / 'models'
        configure_bundled_models(settings_path, models_root, qwen_models_root=qwen_models_root)
        window = CustomerWindow(settings_path)
        window.show()
        return app.exec()
    except Exception as exc:
        traceback.print_exc(file=log)
        if os.name == 'nt':
            import ctypes
            ctypes.windll.user32.MessageBoxW(None, str(exc)+'\n\nLog: '+str(folder/'desktop.log'),
                                             'Voice Action Assistant — startup failed', 0x10)
        return 1
    finally:
        log.flush()


if __name__ == '__main__':
    raise SystemExit(main())
