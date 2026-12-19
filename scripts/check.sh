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
"$PY" -m pytest
