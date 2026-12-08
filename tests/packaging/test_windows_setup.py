"""Execute the actual installer preflight under Windows PowerShell 5.1.

No pip installation, model download or CUDA requirement in this regression test.
"""
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import pytest

ROOT=Path(__file__).resolve().parents[2]


@pytest.mark.skipif(os.name != 'nt', reason='Windows PowerShell 5.1 regression')
def test_legacy_powershell_creates_and_reuses_runtime_in_spaced_path(tmp_path):
    spec=importlib.util.spec_from_file_location('setup_bundle_builder',ROOT/'packaging/windows/build_bundle.py')
    builder=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(builder)
    folder=tmp_path/'Voice Assistant with spaces'
    builder.stage(ROOT,folder)
    powershell=Path(os.environ['SystemRoot'])/'System32/WindowsPowerShell/v1.0/powershell.exe'
    for _ in range(2):
        result=subprocess.run([str(powershell),'-NoProfile','-NonInteractive','-ExecutionPolicy','Bypass',
            '-File',str(folder/'packaging/windows/setup.ps1'),'-Python',sys.executable,'-CheckOnly'],
            capture_output=True,text=True,timeout=120)
        assert result.returncode==0,result.stdout+'\n'+result.stderr
        assert 'Runtime checks passed' in result.stdout
    assert (folder/'.venv-desktop/Scripts/python.exe').is_file()
