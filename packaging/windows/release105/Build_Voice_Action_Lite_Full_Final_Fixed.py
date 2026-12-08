"""Build two offline installers from the locally accepted R2 staging payloads.
Run on Windows using the previously validated CPython 3.11.9 interpreter.
No model downloads, pip, training, Git mutation, or changes to the R2 stages.
The signed Microsoft VC++ redistributable is fetched once if not cached.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile

VERSION = '1.0.5'
OLD_BUILD = '1.0.4-R2-20261202-214756-53eec338'
LAUNCHER = r'''"""Single offline launcher. Select GPU runtime only after a real CUDA probe."""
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
'''

HEALTH = r'''"""Read-only installed CPU runtime smoke test. No commands or microphone access."""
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
'''

ISS = r'''#define ProductVersion "1.0.5"
[Setup]
AppId=VoiceActionDesktop.Release105
AppName=Voice Action Desktop
AppVersion={#ProductVersion}
AppVerName=Voice Action Desktop {#ProductVersion} ({#Edition})
DefaultDirName={localappdata}\VoiceActionDesktop\Release105
UsePreviousAppDir=no
DisableDirPage=yes
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
ArchitecturesAllowed=x64os
ArchitecturesInstallIn64BitMode=x64os
MinVersion=10.0.19045
AppMutex=Local\VoiceActionDesktop.Release105
SetupLogging=yes
OutputDir={#InstallerOutput}
OutputBaseFilename=Setup
DiskSpanning=yes
DiskSliceSize=1500000000
SlicesPerDisk=1
Compression=lzma2/fast
SolidCompression=no
CloseApplications=yes
RestartApplications=no
UninstallFilesDir={app}\uninstall
UninstallDisplayName=Voice Action Desktop 1.0.5 ({#Edition})
[Files]
Source: "{#VCRedist}"; DestName: "vc_redist.x64.exe"; Flags: dontcopy
Source: "{#CpuStage}\*"; DestDir: "{app}\Product"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "{#EditionFile}"; DestDir: "{app}"; DestName: "edition.txt"; Flags: ignoreversion
#ifdef FullEdition
Source: "{#QwenStage}\*"; DestDir: "{app}\QwenPack"; Flags: ignoreversion recursesubdirs createallsubdirs
#endif
[Icons]
Name: "{userprograms}\Voice Action Desktop 1.0.5"; Filename: "{app}\Product\runtime\pythonw.exe"; Parameters: "-B ""{app}\Product\release_launcher.py"""; WorkingDir: "{app}\Product"
Name: "{userdesktop}\Voice Action Desktop 1.0.5"; Filename: "{app}\Product\runtime\pythonw.exe"; Parameters: "-B ""{app}\Product\release_launcher.py"""; WorkingDir: "{app}\Product"
[Run]
Filename: "{app}\Product\runtime\pythonw.exe"; Parameters: "-B ""{app}\Product\release_launcher.py"""; WorkingDir: "{app}\Product"; Description: "Open Voice Action Desktop"; Flags: postinstall nowait skipifsilent; Check: HealthPassed
[Code]
var InstallHealthy: Boolean;
function InitializeSetup(): Boolean;
var PreviousEdition: AnsiString;
begin
  Result := True;
  if LoadStringFromFile(ExpandConstant('{localappdata}\VoiceActionDesktop\Release105\edition.txt'), PreviousEdition) then
    if PreviousEdition <> '{#Edition}' then begin
      MsgBox('Uninstall the other Voice Action Desktop 1.0.5 edition before changing editions. Your settings are retained.', mbInformation, MB_OK);
      Result := False;
    end;
end;

function VCRuntimeReady(): Boolean;
var Installed, Major, Minor, Bld, Rbld: Cardinal;
    Key: String;
begin
  Key := 'SOFTWARE\Microsoft\VisualStudio\14.0\VC\Runtimes\x64';
  Result := False;
  if not RegQueryDWordValue(HKLM64, Key, 'Installed', Installed) then Exit;
  if Installed <> 1 then Exit;
  if not RegQueryDWordValue(HKLM64, Key, 'Major', Major) then Exit;
  if not RegQueryDWordValue(HKLM64, Key, 'Minor', Minor) then Exit;
  if not RegQueryDWordValue(HKLM64, Key, 'Bld', Bld) then Exit;
  if not RegQueryDWordValue(HKLM64, Key, 'Rbld', Rbld) then Exit;
  if Major <> {#VCMajor} then begin
    Result := Major > {#VCMajor};
    Exit;
  end;
  if Minor <> {#VCMinor} then begin
    Result := Minor > {#VCMinor};
    Exit;
  end;
  if Bld <> {#VCBuild} then begin
    Result := Bld > {#VCBuild};
    Exit;
  end;
  Result := Rbld >= {#VCRevision};
end;

function PrepareToInstall(var NeedsRestart: Boolean): String;
var Code: Integer;
begin
  Result := '';
  if VCRuntimeReady() then Exit;
  WizardForm.StatusLabel.Caption := 'Installing Microsoft Visual C++ runtime...';
  ExtractTemporaryFile('vc_redist.x64.exe');
  if not ShellExec('runas', ExpandConstant('{tmp}\vc_redist.x64.exe'),
    '/install /quiet /norestart', '', SW_HIDE, ewWaitUntilTerminated, Code) then begin
    Result := 'Microsoft runtime installation could not start. Administrator approval is required.';
    Exit;
  end;
  if (Code = 3010) or (Code = 1641) then begin
    NeedsRestart := True;
    Result := 'Microsoft runtime requires a restart. Restart Windows and run Setup again.';
    Exit;
  end;
  if ((Code <> 0) and (Code <> 1638)) or not VCRuntimeReady() then
    Result := 'Microsoft runtime installation or version verification failed. Code: ' + IntToStr(Code);
end;

function HealthPassed(): Boolean;
begin
  Result := InstallHealthy;
end;

procedure CurStepChanged(CurStep: TSetupStep);
var Code: Integer;
begin
  if CurStep = ssPostInstall then begin
    InstallHealthy := False;
    WizardForm.StatusLabel.Caption := 'Checking installed CPU runtime and model files...';
    if Exec(ExpandConstant('{app}\Product\runtime\python.exe'),
      '-B "' + ExpandConstant('{app}\Product\release_health.py') + '"',
      ExpandConstant('{app}\Product'), SW_HIDE, ewWaitUntilTerminated, Code) then
      InstallHealthy := Code = 0;
    if not InstallHealthy then begin
      Log('Installed runtime health check failed. Automatic launch disabled.');
      SuppressibleMsgBox('Installation health check failed. Do not use this installation until repaired. See Release105State\installation-health.json and the Setup log.', mbError, MB_OK, IDOK);
    end;
  end;
end;

function GetCustomSetupExitCode(): Integer;
begin
  if InstallHealthy then Result := 0 else Result := 100;
end;
'''


def digest(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def say(s):
    print(s,flush=True)


def require(value, message):
    if not value:
        raise RuntimeError(message)


def run(args, cwd=None):
    say('RUN: ' + subprocess.list2cmdline([str(x) for x in args]))
    subprocess.run([str(x) for x in args], cwd=cwd, check=True)


def write(p, content):
    p.write_text(content, encoding='utf-8', newline='\n')


def patch(p, old, new):
    text=p.read_text(encoding='utf-8-sig')
    require(text.count(old)==1, f'Expected unique patch anchor: {p}: {old[:100]}')
    write(p,text.replace(old,new,1))


def load_prior(build, filename, root, manifest):
    report=json.loads((build/filename).read_text(encoding='utf-8-sig'))
    require(report['status']=='passed', f'Prior acceptance failed: {filename}')
    receipt=next((r for r in report['manifests'] if Path(r['file']).name==manifest),None)
    require(receipt and receipt['sha256']==digest(root/manifest), f'Prior receipt mismatch: {manifest}')
    data=json.loads((root/manifest).read_text(encoding='utf-8-sig'))
    require(len(data)==receipt['verified_files'], 'Prior manifest inventory mismatch')
    return data


def clone(root,dst,records,manifest):
    """Copy source and small assets; hardlink only large immutable weights and DLLs."""
    dst.mkdir()
    total=len(records)
    for i,(rel,expected) in enumerate(records.items(),1):
        src=root/rel; target=dst/rel
        require(src.is_file() and not src.is_symlink() and src.resolve().is_relative_to(root.resolve()),f'Missing/unsafe staged file: {src}')
        target.parent.mkdir(parents=True,exist_ok=True)
        large=src.stat().st_size>=64*1024**2
        immutable=rel.startswith('models/') or src.suffix.lower()=='.dll'
        if large and immutable:
            try: os.link(src,target)
            except OSError: shutil.copy2(src,target)
        else:
            shutil.copy2(src,target)
        if i%2000==0 or i==total: say(f'  {dst.name}: {i}/{total} files staged')
    shutil.copy2(root/manifest,dst/manifest)


def patch_cpu(cpu, records):
    app=cpu/'src/desktop_app'
    changed=[]
    def p(name,old,new):
        path=app/name
        patch(path,old,new); changed.append(path)
    p('entrypoint.py', "folder = Path(os.environ.get('LOCALAPPDATA', Path.home()))/'VoiceActionAssistant'/'logs'", "folder = (Path(os.environ['VAA_RELEASE_STATE']) if os.environ.get('VAA_RELEASE_STATE') else Path(os.environ.get('LOCALAPPDATA', Path.home()))/'VoiceActionAssistant')/'logs'")
    p('models.py', "'whisper': ('cpu', 'cuda'),\n                  'distilbert': ('cpu', 'cuda'), 'verifier': ('cpu', 'cuda')", "'whisper': ('cpu',),\n                  'distilbert': ('cpu',), 'verifier': ('cpu',)")
    p('gpu_runtime.py', 'Open Voice Action using the optional Qwen Runtime shortcut.', 'Restart Voice Action after verifying the Full edition and NVIDIA runtime.')
    p('customer_pages.py','import json\n','import json\nimport os\n')
    p('customer_pages.py','        for component in COMPONENTS:\n            self.component.addItem(MODEL_LABELS[component], component)', '        for component in COMPONENTS:\n            if component == "qwen" and os.environ.get("VAA_RELEASE_CUDA") == "0":\n                continue\n            self.component.addItem(MODEL_LABELS[component], component)')
    p('customer_pages.py','        for display, mode in zip(MODE_LABELS, V3_DAILY_MODES):\n            self.mode.addItem(display, mode)', '        for display, mode in zip(MODE_LABELS, V3_DAILY_MODES):\n            if os.environ.get("VAA_RELEASE_CUDA") == "0" and mode != "distilbert_only":\n                continue\n            self.mode.addItem(display, mode)')
    window=app/'customer_window.py'
    text=window.read_text(encoding='utf-8-sig')
    require(text.count('1.0.4')==3,'Unexpected version labels in customer_window.py')
    write(window,text.replace('1.0.4',VERSION)); changed.append(window)
    p('customer_window.py','        else:\n            self.clear_action("Command needs attention")\n            reason = response.get("reason") or response.get("clarification")', '''        else:
            observed = response.get("observation") or {}
            proposal = observed.get("action_proposal") or {}
            intent = proposal.get("intent") if isinstance(proposal, dict) else None
            if not response.get("reason") and not response.get("clarification") and intent in {"NO_ACTION", "OOS"}:
                message = "Command cancelled. No action taken." if intent == "NO_ACTION" else "This request is outside the supported desktop commands. No action taken."
                self.clear_action("No action taken")
                self.add_detail(message)
                self.add_action_footer()
                self.notice(message)
                return
            self.clear_action("Command needs attention")
            reason = response.get("reason") or response.get("clarification")''')
    path=cpu/'release_launcher.py'; write(path,LAUNCHER); changed.append(path)
    path=cpu/'release_health.py'; write(path,HEALTH); changed.append(path)
    # Explicit progress for the expensive manifest gate; no changes to the verification criteria.
    path=cpu/'acceptance/release_inputs.py'
    patch(path,'    for relative, expected in records.items():\n        path = root / relative\n', '    for index, (relative, expected) in enumerate(records.items(), 1):\n        path = root / relative\n        if index % 2000 == 0 or (path.is_file() and path.stat().st_size >= 128 * 1024**2):\n            print(f"Verifying {index}/{len(records)}: {relative}", flush=True)\n'); changed.append(path)
    path=cpu/'acceptance/native_acceptance.py'
    patch(path,'            root = folder / intent\n','            print(f"Native acceptance: {backend} / {intent}", flush=True)\n            root = folder / intent\n'); changed.append(path)
    for path in set(changed):
        compile(path.read_text(encoding='utf-8-sig'),str(path),'exec')
        records[path.relative_to(cpu).as_posix()]=digest(path)
    write(cpu/'cpu-payload-manifest.json',json.dumps(records,indent=2)+'\n')
    say(f'Patched and syntax-checked {len(set(changed))} files.')


def native(cpu,pack,wav,out):
    python=(pack/'gpu-runtime/python.exe') if pack else (cpu/'runtime/python.exe')
    args=[python,'-B','-u',cpu/'acceptance/native_acceptance.py','--app-root',cpu,'--wav',wav,'--audio-kind','synthetic-wav','--report',out]
    if pack: args+=['--qwen-root',pack]
    run(args)
    require(json.loads(out.read_text(encoding='utf-8'))['status']=='passed','Native acceptance failed')


def make_zip(split, output):
    files=[split/'Setup.exe',*sorted(split.glob('Setup-*.bin'))]
    require(len(files)>1 and files[0].is_file(),'Missing split installer files')
    tmp=output.with_name(output.name+'.partial')
    with zipfile.ZipFile(tmp,'x',compression=zipfile.ZIP_STORED,allowZip64=True) as z:
        z.writestr('START-HERE.txt', 'Voice Action Desktop 1.0.5\nExtract all files to one folder before running Setup.exe. Keep all Setup-*.bin files beside Setup.exe.\nWindows 10 22H2 or Windows 11, native x64. Microsoft Visual C++ prerequisite is included; approve UAC if needed.\nFull automatically checks CUDA/NF4; unsupported GPU uses CPU DistilBERT. Whisper remains CPU-only.\nClose the old app before installing. Keep existing versions until acceptance succeeds.\nIf switching Lite/Full, uninstall the other 1.0.5 edition first; settings are retained.\nNo internet is needed during installation. Driver updates are not automatic.\n')
        for f in files:
            say(f'Archiving {f.name} ({f.stat().st_size/1024**3:.2f} GiB)')
            z.write(f,arcname=f.name)
    say(f'Checking ZIP CRC: {output.name}')
    with zipfile.ZipFile(tmp) as z:
        require(z.testzip() is None,'Installer archive CRC mismatch')
    checksum=digest(tmp)
    tmp.rename(output)
    return checksum


def prepare_vcredist(cache, supplied=None):
    """Retrieve only the official system prerequisite, or use a signed local copy."""
    cache.mkdir(parents=True, exist_ok=True)
    target = supplied or cache/'vc_redist.x64.exe'
    # Pass filenames through environment variables, not interpolated shell code.
    env = os.environ.copy()
    env['VAA_VC_REDIST'] = str(target.resolve())
    env['VAA_VC_DOWNLOAD'] = '1' if supplied is None else '0'
    ps = r"""
$ErrorActionPreference = 'Stop'
$p = $env:VAA_VC_REDIST
if (!(Test-Path -LiteralPath $p)) {
  if ($env:VAA_VC_DOWNLOAD -ne '1') { throw 'Specified VC redistributable not found' }
  $tmp = $p + '.download.exe'
  [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
  Invoke-WebRequest -UseBasicParsing -Uri 'https://aka.ms/vc14/vc_redist.x64.exe' -OutFile $tmp
  $sig = Get-AuthenticodeSignature -LiteralPath $tmp
  if ($sig.Status -ne 'Valid' -or $sig.SignerCertificate.Subject -notmatch '(?i)(^|,\s*)O=Microsoft Corporation(,|$)') { throw 'Microsoft signature verification failed' }
  Move-Item -LiteralPath $tmp -Destination $p
}
$sig = Get-AuthenticodeSignature -LiteralPath $p
if ($sig.Status -ne 'Valid' -or $sig.SignerCertificate.Subject -notmatch '(?i)(^|,\s*)O=Microsoft Corporation(,|$)') { throw 'Microsoft signature verification failed' }
$v = (Get-Item -LiteralPath $p).VersionInfo
if (($v.ProductName + ' ' + $v.FileDescription) -notmatch 'Visual C\+\+' -or ($v.ProductName + ' ' + $v.FileDescription + ' ' + $v.OriginalFilename) -notmatch 'x64') { throw 'Expected the Microsoft Visual C++ x64 redistributable' }
[PSCustomObject]@{version=$v.ProductVersion; signer=$sig.SignerCertificate.Subject; sha256=(Get-FileHash -LiteralPath $p -Algorithm SHA256).Hash.ToLowerInvariant()} | ConvertTo-Json -Compress
"""
    result = subprocess.run(['powershell.exe','-NoProfile','-NonInteractive','-Command',ps],env=env,capture_output=True,text=True,errors='replace')
    require(result.returncode==0,'VC++ prerequisite check failed: '+result.stderr[-3000:])
    receipt=json.loads(result.stdout.strip())
    match=re.search(r'(?<!\d)(14)\.(\d+)\.(\d+)(?:\.(\d+))?',receipt['version'])
    require(match,'Unexpected Microsoft VC++ runtime version: '+receipt['version'])
    parts=tuple(int(n or 0) for n in match.groups())
    require(parts >= (14,50,0,0),'Use a current supported Microsoft x64 redistributable.')
    require(receipt['sha256']==digest(target),'VC++ prerequisite hash mismatch')
    receipt['path']=str(target)
    return target, parts, receipt


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--build',type=Path)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--iscc',type=Path)
    parser.add_argument('--vc-redist',type=Path,help='Optional local signed current Microsoft x64 redistributable')
    parser.add_argument('--post-install',choices=['Lite','Full'])
    args=parser.parse_args()
    require(sys.platform=='win32' and sys.version_info[:3]==(3,11,9),'Use the verified Windows Python 3.11.9.')
    local=Path(os.environ['LOCALAPPDATA'])
    original=args.build or local/'VoiceActionDesktop/release-builds'/OLD_BUILD
    compiler=args.iscc or local/'Programs/Inno Setup 6/ISCC.exe'
    env={'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','PYTHONDONTWRITEBYTECODE':'1'}
    os.environ.update(env)
    for key in ('VAA_RELEASE_CUDA','VAA_RELEASE_STATE'): os.environ.pop(key,None)
    source_cpu=original/'cpu-stage'; source_pack=original/'qwen-stage'
    wav_candidates=[Path.home()/'Downloads/Voice_Action_1.0.4_Repair_Candidate_R2_Hotfix/fixtures/open-notepad-synthetic-16k.wav']
    provenance=json.loads((original/'audio-provenance.json').read_text(encoding='utf-8-sig'))
    if provenance.get('path'): wav_candidates.insert(0,Path(provenance['path']))
    wav=next((p for p in wav_candidates if p.is_file()),None)
    require(wav and digest(wav)=='1944896b517570227403848626a2bd43ea6333f57b7c069a2244f959c39429e7','Original verified WAV is unavailable or changed.')
    stamp=time.strftime('%Y%m%d-%H%M%S')
    work=local/'VoiceActionDesktop/release-builds'/f'{VERSION}-Lite-Full-{stamp}'
    work.mkdir(parents=True)
    if args.post_install:
        root=local/'VoiceActionDesktop/Release105'
        require((root/'edition.txt').read_text(encoding='ascii')==args.post_install,'Installed edition differs from requested edition')
        native(root/'Product',None,wav,work/'installed-cpu.json')
        if args.post_install=='Full': native(root/'Product',root/'QwenPack',wav,work/'installed-qwen.json')
        say(f'Installed acceptance passed: {work}')
        return
    require(compiler.is_file(),'Inno Setup compiler not found.')
    output=args.output or Path.home()/'Downloads'/'نسخه دسکتاپ برنامه'
    output.mkdir(parents=True,exist_ok=True)
    names={edition:output/f'VoiceActionDesktop-{VERSION}-{edition}-x64.zip' for edition in ('Lite','Full')}
    require(not any(p.exists() or p.with_name(p.name+'.partial').exists() for p in names.values()),'Final output already exists. Preserve or move it before rebuilding.')
    say('Checking official Microsoft Visual C++ prerequisite...')
    vc, vc_parts, vc_receipt = prepare_vcredist(local/'VoiceActionDesktop/build-prerequisites', args.vc_redist)
    write(work/'vc-redist-receipt.json',json.dumps(vc_receipt,indent=2))
    say('Microsoft signature and SHA-256: PASS (' + vc_receipt['version'] + ')')
    # Compile the actual installer script with tiny stand-ins before copying gigabytes.
    probe = work/'compiler-probe'; probe.mkdir()
    probe_cpu = probe/'Product'; probe_cpu.mkdir()
    probe_pack = probe/'QwenPack'; probe_pack.mkdir()
    (probe_cpu/'probe.txt').write_text('syntax probe', encoding='ascii')
    (probe_pack/'probe.txt').write_text('syntax probe', encoding='ascii')
    probe_marker = probe/'edition.txt'; probe_marker.write_bytes(b'Full')
    probe_iss = probe/'probe.iss'; write(probe_iss, ISS)
    for edition in ('Lite','Full'):
        say(f'Checking {edition} Inno Setup script syntax before staging...')
        defs = [f'/DCpuStage={probe_cpu}',f'/DQwenStage={probe_pack}',f'/DInstallerOutput={probe}',f'/DEdition={edition}',f'/DEditionFile={probe_marker}',f'/DVCRedist={vc}', *[f'/DVC{k}={v}' for k,v in zip(('Major','Minor','Build','Revision'),vc_parts)]]
        if edition == 'Full': defs.append('/DFullEdition')
        run([compiler,'/O-',*defs,probe_iss])
    say('Checking previous acceptance receipts...')
    cpu_records=load_prior(original,'staged-cpu-acceptance.json',source_cpu,'cpu-payload-manifest.json')
    pack_records=load_prior(original,'staged-qwen-acceptance.json',source_pack,'qwen-payload-manifest.json')
    # Estimate peak additional space for the copies and two split+ZIP outputs.
    def copy_bytes(root, records):
        return sum((root/rel).stat().st_size for rel in records
                   if not ((root/rel).stat().st_size >= 64*1024**2 and
                           (rel.startswith('models/') or Path(rel).suffix.lower()=='.dll')))
    old_lite=original/'VoiceActionAssistant-Setup-x64-1.0.4-R2-CPU-Candidate.zip'
    old_gpu=original/'VoiceActionAssistant-Qwen-x64-1.0.4-R2-Candidate.zip'
    if old_lite.is_file() and old_gpu.is_file():
        archives=2*old_lite.stat().st_size+old_gpu.stat().st_size
        staging=copy_bytes(source_cpu,cpu_records)+copy_bytes(source_pack,pack_records)
        if os.path.splitdrive(str(work))[0].casefold()==os.path.splitdrive(str(output))[0].casefold():
            estimate=int((2*archives+staging)*1.10)+1024**3
            free=shutil.disk_usage(work).free
            say(f'Estimated additional disk requirement: {estimate/1024**3:.1f} GiB; free: {free/1024**3:.1f} GiB')
            require(free>=estimate,'Insufficient free disk space for two installers. No existing payloads were deleted.')
    cpu=work/'Product'; pack=work/'QwenPack'
    say('Reusing validated stages without downloads...')
    clone(source_cpu,cpu,cpu_records,'cpu-payload-manifest.json')
    clone(source_pack,pack,pack_records,'qwen-payload-manifest.json')
    patch_cpu(cpu,cpu_records)
    # Re-run acceptance against the changed payload, not the original source tree.
    os.environ['VAA_HEALTH_STATE']=str(work/'health-probe')
    try:
        run([cpu/'runtime/python.exe','-B','-u',cpu/'release_health.py'])
    finally:
        os.environ.pop('VAA_HEALTH_STATE',None)
    require(json.loads((work/'health-probe/installation-health.json').read_text())['status']=='passed','Staged CPU health check failed')
    say('CPU staged acceptance...')
    native(cpu,None,wav,work/'staged-cpu-acceptance.json')
    say('Qwen staged acceptance...')
    native(cpu,pack,wav,work/'staged-qwen-acceptance.json')
    script=work/'VoiceActionUnified.iss'; write(script,ISS)
    results={}
    for edition in ('Lite','Full'):
        say(f'Compiling {edition} installer...')
        split=work/edition; split.mkdir()
        marker=work/f'{edition}.edition.txt'; marker.write_bytes(edition.encode('ascii'))
        defines=[f'/DCpuStage={cpu}',f'/DQwenStage={pack}',f'/DInstallerOutput={split}',f'/DEdition={edition}',f'/DEditionFile={marker}']
        defines += [f'/DVCRedist={vc}', *[f'/DVC{k}={v}' for k,v in zip(('Major','Minor','Build','Revision'),vc_parts)]]
        if edition=='Full': defines.append('/DFullEdition')
        require(digest(vc)==vc_receipt['sha256'],'VC++ prerequisite changed since verification')
        run([compiler,'/Qp',*defines,script])
        checksum=make_zip(split,names[edition])
        results[edition]={'file':str(names[edition]),'sha256':checksum,'bytes':names[edition].stat().st_size}
        (work/(names[edition].name+'.sha256')).write_text(f'{checksum}  {names[edition].name}\n',encoding='ascii')
        say(f'{edition}: {results[edition]["bytes"]/1024**3:.2f} GiB | SHA256 {checksum}')
    write(work/'release-receipt.json',json.dumps({'status':'candidate-built','source_build':str(original),'packages':results,'installed_acceptance':'pending','live_mic':'pending','clean_install_and_uninstall':'pending'},indent=2))
    say(f'Both candidates built. Output: {output}\nEvidence: {work}')
    os.startfile(output)

if __name__=='__main__':
    main()
