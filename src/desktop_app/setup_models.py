"""First-run model preparation. Download failures preserve manual setup and the GUI."""
from pathlib import Path
import json
import os
from .model_setup import prepare_models
from src.integration.windows_apps import build_registry, save_registry


def main():
    folder=Path(os.environ.get('LOCALAPPDATA',Path.home()))/'VoiceActionAssistant'
    path=folder/'desktop-config.json'
    config=json.loads(path.read_text(encoding='utf-8')) if path.is_file() else {'roots':[],'apps':build_registry([]),'models':{}}
    root=Path(__file__).resolve().parents[2]
    search=[root/'models',Path.home()/'Downloads']
    # Search the user's already-selected model folders, not whole drives.
    for spec in config.get('models',{}).values():
        if spec.get('path'):search.append(Path(spec['path']).parent)
    result=prepare_models(config.get('models',{}),search_roots=search)
    config['models']=result['models']
    save_registry(config,path)
    save_registry(result,folder/'logs/model-setup.json')
    for name,status in result['components'].items():
        print(name+': '+status['status']+' — '+status['detail'],flush=True)
    print('Model choices saved. Any private/unavailable files can be selected manually in Model Lab.',flush=True)
    return 0


if __name__=='__main__':
    raise SystemExit(main())
