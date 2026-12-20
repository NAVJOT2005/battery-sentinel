# Run the same checks as CI (.github/workflows/ci.yml) locally.
# Usage: powershell -ExecutionPolicy Bypass -File scripts/check.ps1
$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)

$python = "python"
if (Test-Path ".venv\Scripts\python.exe") {
    $python = ".venv\Scripts\python.exe"
} elseif (Test-Path ".venv/bin/python") {
    $python = ".venv/bin/python"
}

& $python -m ruff check .
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

& $python -m ruff format --check .
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

# CI sets these; Typer/Rich change colour and wrapping when it sees them.
$env:CI = "true"
$env:GITHUB_ACTIONS = "true"
& $python -m pytest
exit $LASTEXITCODE
