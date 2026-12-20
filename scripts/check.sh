#!/usr/bin/env bash
# Run the same checks as CI (.github/workflows/ci.yml) locally.
# Usage: bash scripts/check.sh   (or ./scripts/check.sh)
set -euo pipefail
cd "$(dirname "$0")/.."

if [ -x ".venv/bin/python" ]; then
    PY=".venv/bin/python"
elif [ -x ".venv/Scripts/python.exe" ]; then
    PY=".venv/Scripts/python.exe"
else
    PY="${PYTHON:-python}"
fi

"$PY" -m ruff check .
"$PY" -m ruff format --check .
# CI sets these; Typer/Rich change colour and wrapping when it sees them.
CI=true GITHUB_ACTIONS=true "$PY" -m pytest
