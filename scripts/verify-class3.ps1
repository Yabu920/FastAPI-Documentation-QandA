param([switch]$Serve)
$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)

function Check([string]$step) {
    if ($LASTEXITCODE -ne 0) { throw "$step failed: exit $LASTEXITCODE" }
}

$python = Join-Path (Get-Location).Path ".venv-rl\Scripts\python.exe"
if (-not (Test-Path $python)) {
    python -m venv .venv-rl
    Check "Create environment"
}
& $python -m pip install -r requirements-rl.txt
Check "Install dependencies"
& $python -m pip install -e . --no-deps
Check "Install package"
$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
& $python -m pytest -m "not slow"
Check "Tests"
& $python -m docqa check-questions
Check "Dataset validation"
& $python -m docqa.rl_evaluate
Check "Offline evaluation"
Write-Host "Reports: reports/rl"
if ($Serve) {
    $env:DOCQA_CONFIG = "configs/rl-offline.json"
    & $python -m uvicorn server.app:app --host 127.0.0.1 --port 8000
    Check "Server"
}
