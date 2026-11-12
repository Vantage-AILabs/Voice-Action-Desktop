[CmdletBinding()]
param(
    [ValidateSet('Existing','CPU','CUDA128')][string]$TorchMode = 'Existing',
    [string]$Python = '',
    [switch]$CheckOnly
)
$ErrorActionPreference = 'Stop'
$root = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..\..'))
Set-Location -LiteralPath $root
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
# pip package installation is allowed; model/private-weight downloads are not.
function Invoke-Checked {
    param([string]$Program, [string[]]$Arguments)
    & $Program @Arguments
    if ($LASTEXITCODE -ne 0) { throw "Command failed ($LASTEXITCODE): $Program" }
}
try {
    $runtime = Join-Path $root '.venv-desktop\Scripts\python.exe'
    $runtimeCheck = Join-Path $PSScriptRoot 'runtime_check.py'
    if (-not (Test-Path -LiteralPath $runtime)) {
        if ($Python) {
            Invoke-Checked $Python @($runtimeCheck)
            Invoke-Checked $Python @('-m','venv', (Join-Path $root '.venv-desktop'))
        } else {
            Invoke-Checked 'py' @('-3.11', $runtimeCheck)
            Invoke-Checked 'py' @('-3.11','-m','venv', (Join-Path $root '.venv-desktop'))
        }
    }
    Invoke-Checked $runtime @($runtimeCheck)
    if ($CheckOnly) {
        Write-Host 'Runtime checks passed; dependency installation was not requested.'
        exit 0
    }
    Invoke-Checked $runtime @('-m','pip','install','--upgrade','pip')
    if ($TorchMode -eq 'CUDA128') {
        Invoke-Checked $runtime @('-m','pip','install','--upgrade','--force-reinstall','torch>=2.6,<3','--index-url','https://download.pytorch.org/whl/cu128')
    } elseif ($TorchMode -eq 'CPU') {
        Invoke-Checked $runtime @('-m','pip','install','--upgrade','--force-reinstall','torch>=2.6,<3','--index-url','https://download.pytorch.org/whl/cpu')
    }
    Invoke-Checked $runtime @('-m','pip','install','-r', (Join-Path $root 'requirements-desktop-app.txt'))
    Invoke-Checked $runtime @('-m','pip','check')
    # Preserve the exact resolved environment locally, never in the app archive.
    & $runtime -m pip freeze | Set-Content -LiteralPath (Join-Path $root '.venv-desktop\installed-requirements.txt') -Encoding UTF8
    Invoke-Checked $runtime @((Join-Path $PSScriptRoot 'diagnose.py'))
    if ($TorchMode -eq 'CUDA128') {
        Invoke-Checked $runtime @($runtimeCheck, '--require-cuda')
    }
    Write-Host 'Setup complete. Launch Start_Voice_Assistant.cmd or VoiceActionAssistant.exe.' -ForegroundColor Green
    Write-Host 'Select your EXISTING model release paths in Model Lab. No model weights were downloaded.'
    exit 0
} catch {
    Write-Host $_ -ForegroundColor Red
    Write-Host 'Setup did not complete. Keep this window output for troubleshooting.'
    exit 1
}
