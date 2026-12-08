"""Build a Windows launcher and an allowlisted distribution; never include weights."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import uuid
import zipfile

ROOT = Path(__file__).resolve().parents[2]
# No configs from a local machine, app approvals, recordings, credentials or weights.
APP_FOLDERS = ('src/desktop_app', 'src/nlu', 'src/resolver', 'src/integration',
               'src/policy', 'src/shared', 'src/executor', 'src/verifier', 'src/integration/v33')
DATA_FILES = ('configs/nlu/schema.json', 'schemas/action_proposal.schema.json',
              'schemas/feature_schema.json',
              'configs/desktop_app/future_training_manifest.json', 'configs/desktop_app/model_sources.json')
ROOT_FILES = ('scripts/windows/Setup_Voice_Assistant.cmd', 'scripts/windows/Setup_Voice_Assistant_GPU.cmd',
              'scripts/windows/Start_Voice_Assistant.cmd', 'scripts/windows/Check_Voice_Assistant.cmd',
              'requirements/desktop-app.txt')
DOC_FILES = ('docs/WINDOWS_VOICE_ASSISTANT_APP.md', 'docs/WINDOWS_MODEL_LAB.md',
             'docs/WINDOWS_EASY_SETUP.md',
             'docs/MODELS_AND_DATA.md')


def stage(source, destination, *, launcher=None, revision='unknown'):
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if destination.exists():
        # Never recursively delete a user-selected existing directory.
        raise FileExistsError('Bundle destination already exists; choose a new empty path')
    destination.mkdir(parents=True)
    paths = [source/name for name in (*DATA_FILES, *ROOT_FILES, *DOC_FILES)]
    for folder in APP_FOLDERS:
        paths.extend(sorted((source/folder).glob('*.py')))
    paths += [source/'packaging/windows'/name for name in ('setup.ps1', 'diagnose.py', 'runtime_check.py')]
    for path in paths:
        if not path.is_file() or path.is_symlink():
            raise FileNotFoundError('Required source file missing or linked: '+str(path))
        target = destination/path.relative_to(source)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    if launcher:
        shutil.copy2(launcher, destination/'VoiceActionAssistant.exe')
    manifest = {'format': 'voice-action-windows-runtime-bundle-v1',
                'revision': revision, 'python': '3.11 x64',
                'weights_included': False, 'requires_runtime_setup': True,
                'built_at': datetime.now(timezone.utc).isoformat(), 'files': {}}
    for path in sorted(destination.rglob('*')):
        if path.is_file():
            manifest['files'][path.relative_to(destination).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    (destination/'bundle-manifest.json').write_text(json.dumps(manifest, indent=2)+'\n', encoding='utf-8')
    return manifest


def archive(folder):
    folder = Path(folder)
    path = folder.with_name(folder.name+'.zip')
    if path.exists():
        raise FileExistsError(path)
    with zipfile.ZipFile(path, 'w', compression=zipfile.ZIP_DEFLATED) as zip:
        for file in sorted(folder.rglob('*')):
            if file.is_file():
                zip.write(file, str(Path(folder.name)/file.relative_to(folder)))
    checksum = hashlib.sha256(path.read_bytes()).hexdigest()
    path.with_suffix('.zip.sha256').write_text(checksum+'  '+path.name+'\n', encoding='ascii')
    return path


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output', default='dist/VoiceActionAssistant-Windows-x64')
    p.add_argument('--revision', default=os.environ.get('GITHUB_SHA', 'local-unversioned'))
    args = p.parse_args()
    if sys.platform != 'win32':
        p.error('A real Windows machine is required to build the EXE')
    output = Path(args.output).resolve()
    if output.exists() or output.with_name(output.name+'.zip').exists():
        p.error('Output already exists. Use --output with a new path; existing bundles are never deleted.')
    work = ROOT/'build/windows-launcher'/uuid.uuid4().hex
    work.mkdir(parents=True,exist_ok=True)
    # Embed only allowlisted application files, never private weights or settings.
    payload = work/('payload-'+args.revision)
    stage(ROOT,payload,revision=args.revision)
    payload_zip = archive(payload)
    subprocess.run([sys.executable, '-m', 'PyInstaller', '--noconfirm', '--clean', '--onefile',
        '--windowed', '--name', 'VoiceActionAssistant', '--distpath', str(work/'dist'),
        '--workpath', str(work/'work'), '--specpath', str(work),
        '--add-data', str(payload_zip)+':.',
        str(ROOT/'packaging/windows/launcher.py')], check=True, cwd=ROOT)
    stage(ROOT, output, launcher=work/'dist/VoiceActionAssistant.exe', revision=args.revision)
    subprocess.run([str(output/'VoiceActionAssistant.exe'), '--check'], check=True, timeout=30)
    standalone=output.parent/'VoiceActionAssistant-Setup.exe'
    if standalone.exists():raise FileExistsError(standalone)
    shutil.copy2(work/'dist/VoiceActionAssistant.exe',standalone)
    standalone.with_suffix('.exe.sha256').write_text(hashlib.sha256(standalone.read_bytes()).hexdigest()+'  '+standalone.name+'\n')
    print(archive(output))


if __name__ == '__main__':
    main()
