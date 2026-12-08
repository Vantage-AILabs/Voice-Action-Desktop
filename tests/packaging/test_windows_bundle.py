"""Packaging checks do not load weights or imply Windows model validation."""
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
import pytest

ROOT=Path(__file__).resolve().parents[2]


def load(name, path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


builder=load('bundle_builder',ROOT/'packaging/windows/build_bundle.py')
launcher=load('bundle_launcher',ROOT/'packaging/windows/launcher.py')


def test_staged_distribution_has_required_resources_and_no_private_data(tmp_path):
    folder=tmp_path/'distribution'
    manifest=builder.stage(ROOT,folder,revision='test-revision')
    assert manifest['weights_included'] is False
    assert manifest['revision']=='test-revision'
    assert launcher.verify_bundle(folder)==[]
    paths=manifest['files']
    for required in ('src/desktop_app/entrypoint.py','configs/nlu/schema.json',
                     'schemas/action_proposal.schema.json','packaging/windows/setup.ps1',
                     'scripts/windows/Setup_Voice_Assistant_GPU.cmd','scripts/windows/Check_Voice_Assistant.cmd',
                     'requirements/desktop-app.txt'):
        assert required in paths
    assert not any(p.endswith(('.pt','.safetensors','.wav','.sqlite3')) for p in paths)
    assert not any('registry.json' in p or '.venv' in p or '__pycache__' in p for p in paths)
    (folder/'configs/nlu/schema.json').write_text('{}')
    assert launcher.verify_bundle(folder)


def test_builder_refuses_to_replace_existing_folder(tmp_path):
    marker=tmp_path/'valuable.txt'
    marker.write_text('keep')
    with pytest.raises(FileExistsError):builder.stage(ROOT,tmp_path)
    assert marker.read_text()=='keep'


def test_manifest_traversal_is_rejected(tmp_path):
    (tmp_path/'bundle-manifest.json').write_text(json.dumps({'files':{'../outside':'hash'}}))
    assert launcher.verify_bundle(tmp_path)==['Unsafe bundle entry: ../outside']


def test_launch_uses_fixed_argv_and_runtime(tmp_path):
    runtime=tmp_path/'.venv-desktop/Scripts'
    runtime.mkdir(parents=True)
    (runtime/'pythonw.exe').touch()
    code=tmp_path/'src/desktop_app'
    code.mkdir(parents=True)
    (code/'entrypoint.py').touch()
    assert launcher.command(tmp_path)==[str(runtime/'pythonw.exe'),'-m','src.desktop_app.entrypoint']


def test_missing_runtime_is_reported(tmp_path):
    with pytest.raises(FileNotFoundError,match='automatic setup'):
        launcher.command(tmp_path)


def test_check_is_noninteractive_without_valid_bundle(tmp_path,monkeypatch):
    monkeypatch.setattr(launcher,'bundle_root',lambda:tmp_path)
    assert launcher.main(['--check'])==1


def test_embedded_installer_unpacks_to_version_folder_without_private_weights(tmp_path):
    staged=tmp_path/'payload-test'
    builder.stage(ROOT,staged,revision='test-version')
    archive=builder.archive(staged)
    installed=launcher.install_payload(archive,tmp_path/'installed')
    assert installed.name=='test-version'
    assert launcher.verify_bundle(installed)==[]
    assert (installed/'configs/desktop_app/model_sources.json').is_file()
    assert launcher.install_payload(archive,tmp_path/'installed')==installed


def test_runtime_pointer_and_setup_arguments_preserve_manual_option(tmp_path,monkeypatch):
    runtime=tmp_path/'existing env/Scripts/python.exe'
    runtime.parent.mkdir(parents=True);runtime.touch()
    (runtime.parents[1]/'pyvenv.cfg').touch()
    (tmp_path/'runtime.json').write_text(json.dumps({'python':str(runtime)}))
    monkeypatch.setattr(launcher,'user_folder',lambda:tmp_path/'user')
    assert launcher.runtime_python(tmp_path)==runtime
    cmd=launcher.setup_command(tmp_path)
    assert '-PrepareModels' in cmd and '-LaunchAfterSetup' in cmd
    assert '-RuntimeDirectory' in cmd
    assert str(runtime.parents[1]) in cmd


def test_installed_bundle_imports_verifier_feature_schema(tmp_path):
    """Exercise verifier initialization from the shipped payload, not the checkout."""
    staged = tmp_path / 'payload-verifier-test'
    builder.stage(ROOT, staged, revision='verifier-test')
    installed = launcher.install_payload(builder.archive(staged), tmp_path / 'installed')
    env = dict(os.environ, PYTHONPATH=str(installed))
    check = subprocess.run(
        [sys.executable, '-c',
         'from src.verifier.features import FEATURE_NAMES, pack_features; '
         'assert FEATURE_NAMES; '
         'assert len(pack_features({})) == 2 * len(FEATURE_NAMES)'],
        cwd=tmp_path, env=env, capture_output=True, text=True,
    )
    assert check.returncode == 0, check.stderr
    assert 'schemas/feature_schema.json' in json.loads(
        (installed / 'bundle-manifest.json').read_text(encoding='utf-8')
    )['files']
