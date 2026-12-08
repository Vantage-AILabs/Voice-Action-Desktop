"""Single-file Windows bootstrap with an embedded allowlisted application payload.

Project weights are fetched only by the explicit setup phase. Private failures
open the same application with all manual model controls preserved.
"""
from __future__ import annotations
import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys
import tempfile
import zipfile


def user_folder():
    return Path(os.environ.get('LOCALAPPDATA',Path.home()))/'VoiceActionAssistant'


def verify_bundle(root):
    manifest=Path(root)/'bundle-manifest.json'
    if not manifest.is_file():return ['Bundle manifest missing']
    value=json.loads(manifest.read_text(encoding='utf-8-sig'))
    failures=[]
    for name,expected in value['files'].items():
        rel=Path(name);path=Path(root)/rel
        if rel.is_absolute() or '..' in rel.parts or not path.resolve().is_relative_to(Path(root).resolve()):
            failures.append('Unsafe bundle entry: '+name)
        elif not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
            failures.append('Missing or changed bundle file: '+name)
    return failures


def install_payload(archive, destination):
    """Install a version into a new managed folder, retaining old versions/settings."""
    with zipfile.ZipFile(archive) as z:
        manifests=[n for n in z.namelist() if n.endswith('/bundle-manifest.json')]
        if len(manifests)!=1:raise ValueError('Invalid embedded manifest')
        manifest_name=manifests[0];prefix=manifest_name[:-len('bundle-manifest.json')]
        manifest=json.loads(z.read(manifest_name))
        revision=manifest['revision']
        if not revision or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_' for c in revision):
            raise ValueError('Invalid payload revision')
        base=Path(destination);base.mkdir(parents=True,exist_ok=True)
        target=base/revision
        if target.exists():
            failures=verify_bundle(target)
            if failures:raise ValueError('Installed application files changed: '+failures[0])
            return target
        temp=Path(tempfile.mkdtemp(prefix='install-',dir=base))
        try:
            for name,expected in manifest['files'].items():
                parts=PurePosixPath(name).parts
                if not parts or name.startswith('/') or '..' in parts or '\\' in name or ':' in name:
                    raise ValueError('Unsafe embedded path')
                data=z.read(prefix+name)
                if hashlib.sha256(data).hexdigest()!=expected:raise ValueError('Embedded checksum mismatch')
                path=temp.joinpath(*parts);path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(data)
            (temp/'bundle-manifest.json').write_text(json.dumps(manifest),encoding='utf-8')
            temp.rename(target)
        finally:
            if temp.exists():shutil.rmtree(temp)
        return target


def bundle_root():
    if getattr(sys,'frozen',False):
        embedded=list(Path(getattr(sys,'_MEIPASS',Path(sys.executable).parent)).glob('payload-*.zip'))
        if len(embedded)==1:return install_payload(embedded[0],user_folder()/'app')
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parents[2]


def runtime_python(root):
    pointer=Path(root)/'runtime.json'
    if pointer.is_file():
        path=Path(json.loads(pointer.read_text(encoding='utf-8-sig'))['python'])
        if path.is_absolute() and path.is_file():return path
    return Path(root)/'.venv-desktop/Scripts/python.exe'


def reusable_runtime(root):
    candidates=[runtime_python(root),user_folder()/'runtime/Scripts/python.exe']
    pointer=user_folder()/'runtime-location.json'
    if pointer.is_file():
        candidates.append(Path(json.loads(pointer.read_text(encoding='utf-8-sig'))['python']))
    config=user_folder()/'desktop-config.json'
    if config.is_file():
        selections=json.loads(config.read_text(encoding='utf-8-sig')).get('models',{})
        for spec in selections.values():
            if not spec.get('path'):continue
            for parent in list(Path(spec['path']).parents)[:7]:
                candidates.append(parent/'.venv-desktop/Scripts/python.exe')
    for candidate in candidates:
        if candidate.is_file() and (candidate.parents[1]/'pyvenv.cfg').is_file():
            return candidate.parents[1]
    return user_folder()/'runtime'


def command(root,*,console=False):
    exe=runtime_python(root)
    if not console:exe=exe.with_name('pythonw.exe')
    if not exe.is_file():raise FileNotFoundError('Python runtime is not installed; run the automatic setup.')
    if not (Path(root)/'src/desktop_app/entrypoint.py').is_file():raise FileNotFoundError('Application payload is missing')
    return [str(exe),'-m','src.desktop_app.entrypoint']


def setup_command(root):
    powershell=Path(os.environ.get('SystemRoot',r'C:\Windows'))/'System32/WindowsPowerShell/v1.0/powershell.exe'
    return [str(powershell),'-NoProfile','-ExecutionPolicy','Bypass','-File',
            str(Path(root)/'packaging/windows/setup.ps1'),'-TorchMode','Auto',
            '-RuntimeDirectory',str(reusable_runtime(root)),'-PrepareModels','-LaunchAfterSetup']


def main(argv=None):
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    parser.add_argument('--console',action='store_true')
    parser.add_argument('--setup',action='store_true',help='Rerun automatic setup; manual model selection is retained')
    args=parser.parse_args(argv)
    try:
        root=bundle_root()
        failures=verify_bundle(root)
        if failures:raise RuntimeError('\n'.join(failures[:15]))
        if args.check:return 0
        if args.setup or not (root/'setup-complete.json').is_file() or not runtime_python(root).is_file():
            if os.name!='nt':raise OSError('Automatic installer requires Windows')
            flags=getattr(subprocess,'CREATE_NEW_CONSOLE',0)
            subprocess.Popen(setup_command(root),cwd=str(root),shell=False,creationflags=flags)
        else:
            subprocess.Popen(command(root,console=args.console),cwd=str(root),shell=False)
        return 0
    except Exception as exc:
        if args.check:
            if sys.stderr:print(str(exc),file=sys.stderr)
        elif os.name=='nt':
            ctypes.windll.user32.MessageBoxW(None,str(exc),'Voice Action Assistant — setup',0x10)
        elif sys.stderr:print(str(exc),file=sys.stderr)
        return 1


if __name__=='__main__':raise SystemExit(main())
