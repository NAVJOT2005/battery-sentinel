# Run the same commands as CI (.github/workflows/ci.yml), in the same order.
# Usage: powershell -ExecutionPolicy Bypass -File scripts/check.ps1
$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)

$python = "python"
if (Test-Path ".venv\Scripts\python.exe") {
    $python = ".venv\Scripts\python.exe"
} elseif (Test-Path ".venv/bin/python") {
    $python = ".venv/bin/python"
}

function Invoke-Step {
    param([string[]]$StepArgs)
    & $python @StepArgs
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

# CI sets these on every step; Typer/Rich change colour and wrapping when it sees them.
$env:CI = "true"
$env:GITHUB_ACTIONS = "true"

Invoke-Step @("-m", "pip", "install", "--upgrade", "pip")
Invoke-Step @("-m", "pip", "install", "-r", "requirements.lock")
Invoke-Step @("-m", "pip", "install", "-e", ".", "--no-deps")
Invoke-Step @("-m", "ruff", "check", ".")
Invoke-Step @("-m", "ruff", "format", "--check", ".")
Invoke-Step @("-m", "pytest")
Invoke-Step @("-m", "sentinel.cli", "gate")
