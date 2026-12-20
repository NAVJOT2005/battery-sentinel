#!/usr/bin/env bash
# Run the same commands as CI (.github/workflows/ci.yml), in the same order.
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

# CI sets these on every step; Typer/Rich change colour and wrapping when it sees them.
export CI=true
export GITHUB_ACTIONS=true

"$PY" -m pip install --upgrade pip
"$PY" -m pip install -r requirements.lock
"$PY" -m pip install -e . --no-deps
"$PY" -m ruff check .
"$PY" -m ruff format --check .
"$PY" -m pytest
"$PY" -m sentinel.cli gate
