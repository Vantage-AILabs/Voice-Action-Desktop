[CmdletBinding()]
param(
    [ValidateSet('Auto','Existing','CPU','CUDA128')][string]$TorchMode = 'Auto',
    [string]$Python = '',
    [switch]$CheckOnly,
    [switch]$PrepareModels,
    [switch]$LaunchAfterSetup,
    [string]$RuntimeDirectory = ''
)
$ErrorActionPreference = 'Stop'
$env:PYTHONUTF8 = '1'
$root = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..\..'))
Set-Location -LiteralPath $root
# Model inference stays local-only. The explicit preparation step below may use the network.
Remove-Item Env:HF_HUB_OFFLINE -ErrorAction SilentlyContinue
Remove-Item Env:TRANSFORMERS_OFFLINE -ErrorAction SilentlyContinue
# Downloads occur only in explicit preparation. Access failures never change sharing permissions.
function Invoke-Checked {
    param([string]$Program, [string[]]$Arguments)
    & $Program @Arguments
    if ($LASTEXITCODE -ne 0) { throw "Command failed ($LASTEXITCODE): $Program" }
}
try {
    $venv = if ($RuntimeDirectory) { [IO.Path]::GetFullPath($RuntimeDirectory) } else { Join-Path $root '.venv-desktop' }
    $runtime = Join-Path $venv 'Scripts\python.exe'
    $runtimeCheck = Join-Path $PSScriptRoot 'runtime_check.py'
    if (-not (Test-Path -LiteralPath $runtime)) {
        if ($Python) {
            Invoke-Checked $Python @($runtimeCheck)
            Invoke-Checked $Python @('-m','venv', $venv)
        } else {
            if (-not $CheckOnly) {
                $pyAvailable = Get-Command py -ErrorAction SilentlyContinue
                $valid = $false
                if ($pyAvailable) {
                    & $pyAvailable.Source -3.11 $runtimeCheck
                    $valid = $LASTEXITCODE -eq 0
                }
                if (-not $valid) {
                    Write-Host 'Installing Python 3.11 x64 using Windows Package Manager...'
                    Invoke-Checked 'winget' @('install','--exact','--id','Python.Python.3.11','--source','winget','--architecture','x64','--scope','user','--accept-package-agreements','--accept-source-agreements')
                    $installed = Join-Path $env:LOCALAPPDATA 'Programs\Python\Python311\python.exe'
                    if (Test-Path -LiteralPath $installed) { $Python = $installed }
                }
            }
            if ($Python) {
                Invoke-Checked $Python @($runtimeCheck)
                Invoke-Checked $Python @('-m','venv', $venv)
            } else {
            Invoke-Checked 'py' @('-3.11', $runtimeCheck)
            Invoke-Checked 'py' @('-3.11','-m','venv', $venv)
            }
        }
    }
    Invoke-Checked $runtime @($runtimeCheck)
    if ($CheckOnly) {
        Write-Host 'Runtime checks passed; dependency installation was not requested.'
        exit 0
    }
    if ($TorchMode -eq 'Auto') {
        $smi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
        if ($smi) { $TorchMode = 'CUDA128' } else { $TorchMode = 'Existing' }
    }
    Invoke-Checked $runtime @('-m','pip','install','--upgrade','pip')
    $installedTorch = & $runtime -c "from importlib.metadata import version; print(version('torch'))" 2>$null
    if ($LASTEXITCODE -ne 0) { $installedTorch = '' }
    $installedTorch = ([string]$installedTorch).Trim()
    if ($TorchMode -eq 'CUDA128' -and $installedTorch -ne '2.10.0+cu128') {
        Invoke-Checked $runtime @('-m','pip','install','torch==2.10.0+cu128','--index-url','https://download.pytorch.org/whl/cu128')
        $installedTorch = '2.10.0+cu128'
    } elseif ($TorchMode -eq 'CPU' -and $installedTorch -notmatch '\+cu\d+$' -and $installedTorch -ne '2.10.0+cpu') {
        Invoke-Checked $runtime @('-m','pip','install','torch==2.10.0+cpu','--index-url','https://download.pytorch.org/whl/cpu')
        $installedTorch = '2.10.0+cpu'
    }
    $requirements = Join-Path $root 'requirements/desktop-app.txt'
    if ($installedTorch) {
        $lock = Join-Path $venv 'torch-constraint.txt'
        "torch==$installedTorch" | Set-Content -LiteralPath $lock -Encoding ASCII
        Invoke-Checked $runtime @('-m','pip','install','-c',$lock,'-r',$requirements)
    } else {
        Invoke-Checked $runtime @('-m','pip','install','-r',$requirements)
    }
    Invoke-Checked $runtime @('-m','pip','check')
    # Preserve the exact resolved environment locally, never in the app archive.
    & $runtime -m pip freeze | Set-Content -LiteralPath (Join-Path $venv 'installed-requirements.txt') -Encoding UTF8
    Invoke-Checked $runtime @((Join-Path $PSScriptRoot 'diagnose.py'))
    if ($TorchMode -eq 'CUDA128') {
        & $runtime $runtimeCheck --require-cuda
        if ($LASTEXITCODE -ne 0) { Write-Host 'CUDA unavailable: Qwen cannot load until the GPU issue is fixed. Manual setup and T36 CPU remain available.' -ForegroundColor Yellow }
    }
    @{ python = $runtime } | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $root 'runtime.json') -Encoding UTF8
    $settingsFolder = Join-Path $env:LOCALAPPDATA 'VoiceActionAssistant'
    New-Item -ItemType Directory -Force -Path $settingsFolder | Out-Null
    @{ python = $runtime } | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $settingsFolder 'runtime-location.json') -Encoding UTF8
    if ($PrepareModels) {
        # Private sources are best effort; missing files keep the manual GUI usable.
        & $runtime -m src.desktop_app.setup_models
        if ($LASTEXITCODE -ne 0) { Write-Host 'Automatic model setup needs attention. Continue with manual Model Lab controls.' -ForegroundColor Yellow }
    }
    @{ complete = $true } | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $root 'setup-complete.json') -Encoding UTF8
    Write-Host 'Setup complete. Missing/private models remain available for manual selection in Model Lab.' -ForegroundColor Green
    if ($LaunchAfterSetup) {
        $pythonw = Join-Path $venv 'Scripts\pythonw.exe'
        Start-Process -FilePath $pythonw -ArgumentList @('-m','src.desktop_app.entrypoint') -WorkingDirectory $root
    }
    exit 0
} catch {
    Write-Host $_ -ForegroundColor Red
    Write-Host 'Setup did not complete. Keep this window output for troubleshooting.'
    exit 1
}
