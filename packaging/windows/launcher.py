"""Small frozen Windows launcher; models run in the explicitly installed venv.

Keep the EXE beside src/, schemas/, configs/ and .venv-desktop/. No shell parses
paths; the working directory is independent of where a shortcut is launched.
"""
from __future__ import annotations
import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


def bundle_root():
    return Path(sys.executable).resolve().parent if getattr(sys, 'frozen', False) else Path(__file__).resolve().parents[2]


def verify_bundle(root):
    manifest = root/'bundle-manifest.json'
    if not manifest.is_file():
        return ['Bundle manifest missing']
    value = json.loads(manifest.read_text(encoding='utf-8'))
    failures = []
    for name, expected in value['files'].items():
        rel = Path(name)
        path = root/rel
        if rel.is_absolute() or '..' in rel.parts or not path.resolve().is_relative_to(root.resolve()):
            failures.append('Unsafe bundle entry: '+name)
        elif not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            failures.append('Missing or changed bundle file: '+name)
    return failures


def command(root, *, console=False):
    exe = root/'.venv-desktop'/'Scripts'/('python.exe' if console else 'pythonw.exe')
    if not exe.is_file():
        raise FileNotFoundError('Run Setup_Voice_Assistant.cmd in this folder first. Python 3.11 x64 is required.')
    if not (root/'src'/'desktop_app'/'entrypoint.py').is_file():
        raise FileNotFoundError('Application files are missing. Extract the entire ZIP, not just the EXE.')
    return [str(exe), '-m', 'src.desktop_app.entrypoint']


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--check', action='store_true', help='Validate bundle files without launching')
    parser.add_argument('--console', action='store_true')
    args = parser.parse_args(argv)
    root = bundle_root()
    try:
        failures = verify_bundle(root)
        if failures:
            raise RuntimeError('\n'.join(failures[:15]))
        if args.check:
            return 0
        subprocess.Popen(command(root, console=args.console), cwd=str(root), shell=False)
        return 0
    except Exception as exc:
        # --check is noninteractive so CI cannot hang on a message box.
        if args.check:
            if sys.stderr:
                print(str(exc), file=sys.stderr)
        elif os.name == 'nt':
            ctypes.windll.user32.MessageBoxW(None, str(exc), 'Voice Action Assistant — setup required', 0x10)
        elif sys.stderr:
            print(str(exc), file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
