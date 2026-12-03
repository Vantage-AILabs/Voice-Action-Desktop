[CmdletBinding()]
param(
    [string]$Repository, [string]$ModelRoot, [string]$VerifiedPython,
    [string]$ControlArchive, [string]$QwenArchive, [string]$QwenSelection,
    [string]$PythonEmbedZip, [string]$Iscc, [string]$AcceptanceWav,
    [string]$OriginalInstaller, [string[]]$CacheRoots = @(),
    [switch]$BuildQwenPack, [switch]$Offline, [switch]$PostInstall,
    [string]$OutputRoot = (Join-Path $env:LOCALAPPDATA 'VoiceActionDesktop\release-builds')
)
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$env:PYTHONUTF8 = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'

function Run-Checked([string]$Program, [string[]]$Arguments) {
    & $Program @Arguments | Out-Host
    if ($LASTEXITCODE -ne 0) { throw "$Program failed (exit $LASTEXITCODE). See the build log." }
}

function Find-Input([string]$Provided, [string[]]$Candidates, [string]$Kind, [string]$Label, [switch]$Optional) {
    if ($Provided) { $Candidates = @($Provided) }
    foreach ($path in $Candidates) {
        if ($path -and (Test-Path -LiteralPath $path -PathType $Kind)) {
            return (Resolve-Path -LiteralPath $path).Path
        }
    }
    if ($Provided -or -not $Optional) { throw "Could not locate $Label. Supply its local path." }
}

function Find-Archive([string]$Provided, [string]$Name, [string[]]$Roots, [switch]$Optional) {
    if ($Provided) { return Find-Input $Provided @() Leaf $Name }
    foreach ($root in $Roots) {
        $candidate = Join-Path $root $Name
        if (Test-Path -LiteralPath $candidate -PathType Leaf) { return $candidate }
    }
    foreach ($root in $Roots) {
        if (Test-Path -LiteralPath $root -PathType Container) {
            $found = Get-ChildItem -LiteralPath $root -File -Filter $Name -Recurse -ErrorAction SilentlyContinue |
                Select-Object -First 1
            if ($found) { return $found.FullName }
        }
    }
    if (-not $Optional) { throw "Could not locate $Name. Supply its local path. Model downloads are disabled." }
}

function Get-SourceHash([string]$Path) {
    $utf8 = [Text.UTF8Encoding]::new($false, $true)
    $content = $utf8.GetString([IO.File]::ReadAllBytes($Path)).Replace("`r`n", "`n")
    $sha = [Security.Cryptography.SHA256]::Create()
    try { [BitConverter]::ToString($sha.ComputeHash($utf8.GetBytes($content))).Replace('-', '').ToLowerInvariant() }
    finally { $sha.Dispose() }
}

if ($env:OS -ne 'Windows_NT') { throw 'Run on Windows x64.' }
$vaa = Join-Path $env:LOCALAPPDATA 'VAA'
$productRoot = Join-Path $env:LOCALAPPDATA 'VoiceActionDesktop'
$stamp = [DateTime]::UtcNow.ToString('yyyyMMdd-HHmmss') + '-' + [Guid]::NewGuid().ToString('N').Substring(0,8)
$log = Join-Path $OutputRoot "1.0.4-R2-$stamp"
New-Item -ItemType Directory -Force -Path $log | Out-Null
$log = (Resolve-Path -LiteralPath $log).Path
$bundledWav = Join-Path $PSScriptRoot 'fixtures\open-notepad-synthetic-16k.wav'
$wav = Find-Input $AcceptanceWav @($bundledWav) Leaf 'acceptance WAV'
$audioKind = if ($wav -eq $bundledWav) { 'synthetic-wav' } else { 'recorded-wav' }
@{ kind = $audioKind; phrase = 'Open Notepad'; sha256 = (Get-FileHash -LiteralPath $wav -Algorithm SHA256).Hash.ToLowerInvariant()
   path = $wav; live_microphone_verified = $false } | ConvertTo-Json |
   Set-Content -LiteralPath (Join-Path $log 'audio-provenance.json') -Encoding UTF8

function Test-Payload([string]$App, [string]$Pack, [string]$Name) {
    $runner = Join-Path $App 'acceptance\native_acceptance.py'
    $arguments = @('-B',$runner,'--app-root',$App,'--wav',$wav,'--audio-kind',$audioKind,
                   '--report',(Join-Path $log "$Name.json"))
    $python = Join-Path $App 'runtime\python.exe'
    if ($Pack) {
        $python = Join-Path $Pack 'gpu-runtime\python.exe'
        $arguments += @('--qwen-root',$Pack)
    }
    Run-Checked $python $arguments
}

Start-Transcript -LiteralPath (Join-Path $log 'build-log.txt') | Out-Null
try {
    if ($PostInstall) {
        $pack = if ($BuildQwenPack) { Join-Path $productRoot 'QwenPack' } else { '' }
        Test-Payload (Join-Path $productRoot 'Product') $pack 'installed-acceptance'
        Write-Host "Installed acceptance report: $log"
        return
    }
    $manifest = Get-Content -LiteralPath (Join-Path $PSScriptRoot 'source-overlay.json') -Raw | ConvertFrom-Json
    $git = (Get-Command git.exe -ErrorAction Stop).Source
    $fromGit = & $git rev-parse --show-toplevel 2>$null
    $oneDrive = @($env:OneDrive, $env:OneDriveConsumer, $env:OneDriveCommercial, (Join-Path $env:USERPROFILE 'OneDrive')) |
        Where-Object { $_ -and (Test-Path -LiteralPath $_ -PathType Container) } | Select-Object -Unique
    $projects = @($fromGit, (Join-Path $env:USERPROFILE 'desktop-publish'))
    foreach ($root in $oneDrive) {
        $projects += Join-Path $root 'ChatGPT\Special Topics of AI\desktop-publish'
        foreach ($child in Get-ChildItem -LiteralPath $root -Directory -ErrorAction SilentlyContinue) {
            $projects += Join-Path $child.FullName 'ChatGPT\Special Topics of AI\desktop-publish'
        }
    }
    if ($Repository) { $projects = @($Repository) }
    $Repository = $null
    foreach ($candidate in $projects) {
        if ($candidate -and (Test-Path -LiteralPath (Join-Path $candidate '.git'))) {
            & $git -C $candidate cat-file -e "$($manifest.base_commit)^{commit}" 2>$null
            if ($LASTEXITCODE -eq 0) { $Repository = (Resolve-Path -LiteralPath $candidate).Path; break }
        }
    }
    if (-not $Repository) { throw 'The desktop-publish checkout with the recorded base commit was not found. Use -Repository.' }
    $VerifiedPython = Find-Input $VerifiedPython @((Join-Path $vaa '.venv-cuda-test\Scripts\python.exe')) Leaf 'verified Windows Python'
    Run-Checked $VerifiedPython @('-c','import sys; assert sys.platform.startswith(chr(119)) and sys.version_info[:3] == (3,11,9) and sys.maxsize > 2**32')
    $ModelRoot = Find-Input $ModelRoot @((Join-Path $vaa 'models')) Container 'verified CPU model directories'
    $roots = @($CacheRoots + @($vaa, (Join-Path $env:USERPROFILE 'Downloads'), $Repository, 'G:\My Drive')) |
        Where-Object { $_ -and (Test-Path -LiteralPath $_ -PathType Container) } | Select-Object -Unique
    $ControlArchive = Find-Archive $ControlArchive 'Control750-CT2-FP16-9b107311dd8a.zip' $roots
    if ($BuildQwenPack) {
        $QwenSelection = Find-Input $QwenSelection @((Join-Path $vaa 'qwen-validation\test-model-selection.json')) Leaf 'verified Qwen selection'
        $QwenArchive = Find-Archive $QwenArchive 'qwen4b_lora_adapter_release.zip' $roots
    }
    $OriginalInstaller = Find-Input $OriginalInstaller @('G:\My Drive\VoiceActionAssistant-Setup-x64-1.0.3.zip',
        (Join-Path $env:USERPROFILE 'Downloads\VoiceActionAssistant-Setup-x64-1.0.3.zip')) Leaf 'original installer' -Optional
    if ($OriginalInstaller) {
        Get-FileHash -LiteralPath $OriginalInstaller -Algorithm SHA256 | ConvertTo-Json |
            Set-Content -LiteralPath (Join-Path $log 'original-installer.json') -Encoding UTF8
    }

    $pythonArchiveName = 'python-3.11.9-embed-amd64.zip'
    $PythonEmbedZip = Find-Archive $PythonEmbedZip $pythonArchiveName $roots -Optional
    if (-not $PythonEmbedZip) {
        if ($Offline) { throw 'The embedded CPython archive was not found.' }
        $PythonEmbedZip = Join-Path $log $pythonArchiveName
        Invoke-WebRequest -UseBasicParsing -Uri "https://www.python.org/ftp/python/3.11.9/$pythonArchiveName" -OutFile $PythonEmbedZip
    }
    $pythonSha = '009d6bf7e3b2ddca3d784fa09f90fe54336d5b60f0e0f305c37f400bf83cfd3b'
    if ((Get-FileHash -LiteralPath $PythonEmbedZip -Algorithm SHA256).Hash -ne $pythonSha) {
        throw 'CPython embedded archive SHA-256 mismatch.'
    }
    $compilerPaths = @((Join-Path ${env:ProgramFiles(x86)} 'Inno Setup 6\ISCC.exe'),
        (Join-Path $env:LOCALAPPDATA 'Programs\Inno Setup 6\ISCC.exe'))
    $compiler = Get-Command ISCC.exe -ErrorAction SilentlyContinue
    if ($compiler) { $compilerPaths += $compiler.Source }
    $Iscc = Find-Input $Iscc $compilerPaths Leaf 'Inno Setup' -Optional
    if (-not $Iscc) {
        if ($Offline) { throw 'Inno Setup compiler was not found.' }
        Run-Checked 'winget.exe' @('install','--id','JRSoftware.InnoSetup','--exact','--source','winget',
            '--scope','user','--silent','--accept-package-agreements','--accept-source-agreements')
        $Iscc = Find-Input '' $compilerPaths Leaf 'Inno Setup installed by WinGet'
    }
    Write-Host "`n=== REAL INNO SETUP COMPILER TEST ==="

    $probeDir = Join-Path $log 'compiler-probe'
    New-Item -ItemType Directory -Path $probeDir -Force | Out-Null

    $probe = Join-Path $probeDir 'version-test.iss'
    $stdout = Join-Path $probeDir 'stdout.txt'
    $stderr = Join-Path $probeDir 'stderr.txt'

    @(
        '#if VER < EncodeVer(6,3,0)'
        '#error Inno Setup 6.3 or later is required'
        '#endif'
        '[Setup]'
        'AppName=VAA Compiler Probe'
        'AppVersion=1.0'
        'DefaultDirName={tmp}\VAA-Compiler-Probe'
        'Uninstallable=no'
        'Output=no'
    ) | Set-Content -LiteralPath $probe -Encoding ASCII

    $process = Start-Process `
        -FilePath $Iscc `
        -ArgumentList @('/O-', ('"{0}"' -f $probe)) `
        -RedirectStandardOutput $stdout `
        -RedirectStandardError $stderr `
        -Wait -PassThru -NoNewWindow

    Get-Content -LiteralPath $stdout | Out-Host
    Get-Content -LiteralPath $stderr | Out-Host

    if ($process.ExitCode -ne 0) {
        throw "Inno Setup compiler probe failed. Exit code: $($process.ExitCode)"
    }

    Write-Host "Inno Setup compiler: PASS" -ForegroundColor Green
    foreach ($file in $manifest.files) {
        $payload = Join-Path (Join-Path $PSScriptRoot 'source') $file.path
        if ((Get-SourceHash $payload) -ne $file.after) { throw "Overlay checksum mismatch: $($file.path)" }
    }
    $worktree = Join-Path $log 'worktree'
    Run-Checked $git @('-C',$Repository,'worktree','add','-b',"repair/v1.0.4-r2-$stamp",$worktree,$manifest.base_commit)
    foreach ($file in $manifest.files) {
        $target = Join-Path $worktree $file.path
        if ($file.before) {
            if ((Get-SourceHash $target) -ne $file.before) { throw "Base source mismatch: $($file.path)" }
        } elseif (Test-Path -LiteralPath $target) { throw "Overlay would replace an unexpected file: $($file.path)" }
    }
    foreach ($file in $manifest.files) {
        $target = Join-Path $worktree $file.path
        New-Item -ItemType Directory -Force -Path (Split-Path -Parent $target) | Out-Null
        Copy-Item -LiteralPath (Join-Path (Join-Path $PSScriptRoot 'source') $file.path) -Destination $target -Force
    }
    Run-Checked $git @('-C',$worktree,'-c','core.whitespace=cr-at-eol','diff','--check')
    $offlineDir = Join-Path $worktree 'packaging\windows\offline'
    $stageTool = Join-Path $offlineDir 'release_inputs.py'
    $cpu = Join-Path $log 'cpu-stage'
    $pack = Join-Path $log 'qwen-stage'
    $pipCache = & $VerifiedPython -m pip cache dir
    if ($LASTEXITCODE -ne 0) { throw 'Unable to discover pip cache.' }
    $wheelRoots = @($CacheRoots + @((Join-Path $vaa 'wheelhouse'), (Join-Path $pipCache.Trim() 'wheels'),
        (Join-Path $env:USERPROFILE 'Downloads'), (Join-Path $OutputRoot 'wheel-cache'), $Repository))
    $sharedWheels = Join-Path $OutputRoot 'wheel-cache'
    New-Item -ItemType Directory -Path $sharedWheels -Force | Out-Null

    function Prepare-Wheels([string]$Flavor, [string]$VersionLock) {
        $wheels = Join-Path $log "wheels-$Flavor"
        $receipt = Join-Path $log "wheels-$Flavor.json"
        $reference = Join-Path (Join-Path $PSScriptRoot 'evidence') ((Split-Path -Leaf $VersionLock) + '.index.json')
        $arguments = @((Join-Path $offlineDir 'wheelhouse.py'),$VersionLock,$wheels,$receipt,'--index-receipt',$reference)
        if ($Offline) { $arguments += '--offline' }
        Run-Checked $VerifiedPython ($arguments + $wheelRoots)
        Get-ChildItem -LiteralPath $wheels -Filter '*.whl' -File |
            ForEach-Object {
                $cached = Join-Path $sharedWheels $_.Name
                if (-not (Test-Path -LiteralPath $cached)) {
                    Copy-Item -LiteralPath $_.FullName -Destination $cached
                }
            }
        return @{ Wheels = $wheels; HashLock = [IO.Path]::ChangeExtension($receipt,'.lock') }
    }

    function Install-Locked($WheelSet, [string]$Destination) {
        Run-Checked $VerifiedPython @('-m','pip','--isolated','install','--no-index','--find-links',$WheelSet.Wheels,
            '--no-deps','--no-compile','--only-binary=:all:','--require-hashes','--target',$Destination,'-r',$WheelSet.HashLock)
    }

    function New-Runtime([string]$Stage, [string]$Flavor, [string]$Runtime) {
        $lock = Join-Path $offlineDir "windows-x64-$Flavor.lock"
        $wheels = Prepare-Wheels $Flavor $lock
        $root = Join-Path $Stage $Runtime
        Expand-Archive -LiteralPath $PythonEmbedZip -DestinationPath $root
        $search = @('python311.zip','.', 'Lib\site-packages','..','import site')
        $search | Set-Content -LiteralPath (Join-Path $root 'python311._pth') -Encoding ASCII
        $packages = Join-Path $root 'Lib\site-packages'
        Install-Locked $wheels $packages
        Run-Checked (Join-Path $root 'python.exe') @('-B',$stageTool,'verify_runtime',$packages,$lock)
    }

    function New-Installer([string]$Stage, [string]$Name, [switch]$Qwen) {
        $output = Join-Path $log "$Name-inno"
        New-Item -ItemType Directory -Path $output | Out-Null
        $defines = @('/Qp',"/DStageDir=$Stage","/DInstallerOutput=$output")
        if ($Qwen) { $defines += '/DQwenPack' }
        Run-Checked $Iscc ($defines + @(Join-Path $offlineDir 'VoiceAction.iss'))
        Run-Checked $VerifiedPython @($stageTool,'archive',$output,(Join-Path $log "$Name.zip"))
    }

    $testWheels = Prepare-Wheels 'test' (Join-Path $offlineDir 'windows-test.lock')
    $testTools = Join-Path $log 'test-tooling'
    Install-Locked $testWheels $testTools
    $previousPath = $env:PYTHONPATH
    $previousQt = $env:QT_QPA_PLATFORM
    Push-Location -LiteralPath $worktree
    try {
        $env:PYTHONPATH = $testTools
        $env:QT_QPA_PLATFORM = 'offscreen'
        Run-Checked $VerifiedPython @('-m','pytest','-q','tests/desktop_app','tests/executor','tests/packaging',
            'tests/integration/test_dialogue_routing.py','tests/integration/test_desktop_dry_run.py',
            'tests/integration/test_unified_nlu_runtime.py','tests/integration/test_v2_nlu_modes.py',
            'tests/integration/test_windows_app_registry.py','tests/integration/test_windows_preflight.py',
            'tests/integration/test_qwen_batch_encoding.py','tests/integration/test_v33_integration.py',
            ("--junitxml=" + (Join-Path $log 'windows-tests.xml')))
    } finally {
        $env:PYTHONPATH = $previousPath
        $env:QT_QPA_PLATFORM = $previousQt
        Pop-Location
    }

    Run-Checked $VerifiedPython @($stageTool,'stage_cpu',$cpu,$ModelRoot,$ControlArchive)
    New-Runtime $cpu cpu runtime
    Run-Checked $VerifiedPython @($stageTool,'seal',$cpu,'cpu-payload-manifest.json')
    Test-Payload $cpu '' 'staged-cpu-acceptance'
    if ($BuildQwenPack) {
        Run-Checked $VerifiedPython @($stageTool,'stage_qwen',$pack,$QwenSelection,$QwenArchive)
        New-Runtime $pack cuda gpu-runtime
        Run-Checked $VerifiedPython @($stageTool,'seal',$pack,'qwen-payload-manifest.json')
        Test-Payload $cpu $pack 'staged-qwen-acceptance'
    }
    New-Installer $cpu 'VoiceActionAssistant-Setup-x64-1.0.4-R2-CPU-Candidate'
    if ($BuildQwenPack) { New-Installer $pack 'VoiceActionAssistant-Qwen-x64-1.0.4-R2-Candidate' -Qwen }
    Write-Host "Candidate build and evidence: $log"
} finally {
    Stop-Transcript | Out-Null
}
