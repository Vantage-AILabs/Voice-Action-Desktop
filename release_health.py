"""Read-only installed CPU runtime smoke test. No commands or microphone access."""
import json
import os
from pathlib import Path
import sys
import traceback

root = Path(__file__).resolve().parent
state = Path(os.environ.get('VAA_HEALTH_STATE') or (Path(os.environ['LOCALAPPDATA'])/'VoiceActionDesktop/Release105State'))
state.mkdir(parents=True, exist_ok=True)
report = state/'installation-health.json'
os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', QT_QPA_PLATFORM='offscreen')
try:
    sys.path.insert(0, str(root))
    import torch, ctranslate2, faster_whisper, transformers, peft, sounddevice, psutil
    from PySide6.QtWidgets import QApplication
    from src.desktop_app.models import inspect_release, R2_SHA
    assert torch.__version__ == '2.10.0+cpu' and not torch.cuda.is_available()
    assert (torch.ones(2) + 1).tolist() == [2.0, 2.0]
    assert 'int8' in ctranslate2.get_supported_compute_types('cpu')
    app = QApplication([])
    for name in ('whisper','distilbert','verifier'):
        spec = {'path':str(root/'models'/name),'device':'cpu'}
        details = inspect_release(name,spec)
        assert details['ready_to_load'], name
        if name == 'verifier':
            assert details.get('model_sha256') == R2_SHA
    memory = psutil.virtual_memory()
    data = {'status':'passed','scope':'CPU imports, tensor, Qt, bundled model inspection','full_native_acceptance':'separate', 'physical_ram_gib':round(memory.total/1024**3,2), 'available_ram_gib':round(memory.available/1024**3,2), 'ram_advisory': '8 GiB RAM recommended for Lite; 16 GiB for Full' if memory.total < 8*1024**3 else None}
except Exception:
    data = {'status':'failed','traceback':traceback.format_exc()}
report.write_text(json.dumps(data,indent=2),encoding='utf-8')
raise SystemExit(0 if data['status']=='passed' else 1)
