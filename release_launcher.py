"""Single offline launcher. Select GPU runtime only after a real CUDA probe."""
import ctypes
import json
import os
from pathlib import Path
import subprocess
import sys

PRODUCT = Path(__file__).resolve().parent
PACK = PRODUCT.parent / 'QwenPack'
STATE = Path(os.environ['LOCALAPPDATA']) / 'VoiceActionDesktop' / 'Release105State'
PROBE = """
import torch
from bitsandbytes.nn import Linear4bit
assert torch.version.cuda == '12.8' and torch.cuda.is_available()
assert torch.cuda.get_device_capability(0) >= (6, 0)
free, total = torch.cuda.mem_get_info()
assert free >= 4 * 1024**3, f'Qwen requires a conservative 4 GiB free VRAM at startup; free={free/1024**3:.2f} GiB'
x = torch.ones((2, 64), device='cuda', dtype=torch.float16)
layer = Linear4bit(64, 64, bias=False, compute_dtype=torch.float16, quant_type='nf4').to('cuda')
y = layer(x)
torch.cuda.synchronize()
assert bool(torch.isfinite(y).all().item())
"""

def ready_pack():
    return all(p.is_file() for p in (
        PACK / 'qwen-payload-manifest.json',
        PACK / 'gpu-runtime/python.exe', PACK / 'gpu-runtime/pythonw.exe',
        PACK / 'models/qwen/adapter/adapter_config.json',
        PACK / 'models/qwen/adapter/adapter_model.safetensors',
        PACK / 'models/qwen/base/config.json'))

def clean_env():
    env = os.environ.copy()
    for key in ('PYTHONPATH', 'PYTHONHOME'):
        env.pop(key, None)
    env.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', PYTHONDONTWRITEBYTECODE='1')
    return env

def probe_gpu():
    if not ready_pack():
        return False, 'Qwen pack is incomplete.'
    try:
        result = subprocess.run([str(PACK/'gpu-runtime/python.exe'), '-B', '-c', PROBE],
            capture_output=True, text=True, errors='replace', timeout=60,
            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0), cwd=str(PACK), env=clean_env())
        return result.returncode == 0, (result.stderr or result.stdout)[-1800:]
    except (OSError, subprocess.SubprocessError) as exc:
        return False, str(exc)

def notify(message):
    ctypes.windll.user32.MessageBoxW(None, message, 'Voice Action Desktop', 0x40)

def write_settings(path, data):
    tmp = path.with_suffix('.tmp-' + str(os.getpid()))
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding='utf-8')
    os.replace(tmp, path)

def init_settings(gpu):
    STATE.mkdir(parents=True, exist_ok=True)
    path = STATE/'desktop-config.json'
    if path.is_file():
        data = json.loads(path.read_text(encoding='utf-8-sig'))
    else:
        old = Path(os.environ['LOCALAPPDATA'])/'VoiceActionAssistant/desktop-config.json'
        data = json.loads(old.read_text(encoding='utf-8-sig')) if old.is_file() else {}
        # Migrate preferences and permissions, not stale model references.
        if not isinstance(data, dict):
            raise ValueError('Invalid previous application configuration.')
        data.pop('models', None)
    if not isinstance(data, dict):
        raise ValueError('Invalid application configuration.')
    if 'roots' not in data:
        data['roots'] = []
    if 'apps' not in data:
        from src.integration.windows_apps import build_registry
        data['apps'] = build_registry([])
    specs = data.setdefault('models', {})
    if not isinstance(specs, dict):
        raise ValueError('Invalid model configuration.')
    markers = {'whisper':'model.bin','distilbert':'model/model.pt','verifier':'model.safetensors'}
    for name in ('whisper','distilbert','verifier'):
        folder = PRODUCT/'models'/name
        previous = specs.get(name) or {}
        if (not isinstance(previous, dict) or not previous.get('path')
                or previous.get('bundle_managed') is True
                or not (Path(previous['path'])/markers[name]).is_file()):
            specs[name] = {'path': str(folder), 'device':'cpu', 'bundle_managed':True}
        else:
            previous['device'] = 'cpu'
    if gpu:
        specs['qwen'] = {'path':str(PACK/'models/qwen/adapter'),
            'base_path':str(PACK/'models/qwen/base'), 'device':'cuda', 'bundle_managed':True}
        data.setdefault('nlu_mode','distilbert_only')
    else:
        specs.pop('qwen', None)
        if data.get('nlu_mode') not in (None, 'distilbert_only'):
            notify('Qwen is not available in this runtime. DistilBERT T36 will be used. No command has been executed.')
        data['nlu_mode'] = 'distilbert_only'
    write_settings(path, data)

def main():
    STATE.mkdir(parents=True, exist_ok=True)
    edition = (PRODUCT.parent/'edition.txt').read_text(encoding='ascii').strip()
    gpu = '--gpu-child' in sys.argv[1:]
    if gpu:
        expected = PACK/'gpu-runtime/pythonw.exe'
        if edition != 'Full' or Path(sys.executable).resolve() != expected.resolve() or not ready_pack():
            raise RuntimeError('GPU launcher did not start from the installed GPU runtime.')
    elif edition == 'Full':
        ok, detail = probe_gpu()
        (STATE/'launcher-gpu-probe.log').write_text(('PASS\n' if ok else 'FAIL\n') + detail, encoding='utf-8')
        if ok:
            subprocess.Popen([str(PACK/'gpu-runtime/pythonw.exe'), '-B', str(Path(__file__).resolve()), '--gpu-child'],
                             cwd=str(PRODUCT), creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0), env=clean_env())
            return 0
        notify('CUDA/NF4 is unavailable. Voice Action will start in CPU mode using DistilBERT. See launcher-gpu-probe.log for details.')
    os.environ['VAA_RELEASE_STATE'] = str(STATE)
    os.environ['VAA_RELEASE_CUDA'] = '1' if gpu else '0'
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    # Keep only one desktop process active for the shared configuration.
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.CreateMutexW.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_wchar_p]
    kernel.CreateMutexW.restype = ctypes.c_void_p
    mutex = kernel.CreateMutexW(None, False, 'Local\\VoiceActionDesktop.Release105')
    if not mutex:
        raise ctypes.WinError(ctypes.get_last_error())
    if ctypes.get_last_error() == 183:
        notify('Voice Action Desktop is already running.')
        return 0
    sys.path.insert(0,str(PRODUCT))
    init_settings(gpu)
    sys.argv = [sys.argv[0]]
    from src.desktop_app.entrypoint import main as desktop_main
    return desktop_main(qwen_models_root=PACK/'models' if gpu else None)

if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except Exception as exc:
        import traceback
        STATE.mkdir(parents=True, exist_ok=True)
        (STATE/'launcher-error.log').write_text(traceback.format_exc(), encoding='utf-8')
        ctypes.windll.user32.MessageBoxW(None, str(exc) + '\nLog: ' + str(STATE/'launcher-error.log'), 'Voice Action startup failed', 0x10)
        raise SystemExit(1)
