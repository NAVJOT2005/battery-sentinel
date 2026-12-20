"""Run the Typer CLI in tests without colour codes or terminal wrapping.

CI sets ``CI=true`` and ``GITHUB_ACTIONS=true``. Typer/Rich then emits ANSI
colour codes and wraps help text, which splits words in assertions. Every CLI
test calls :func:`run_cli` so the output is the same on a laptop and in CI.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from typer.testing import CliRunner

from sentinel.cli import app

ANSI_RE = re.compile(r"\x1b(?:\[[0-9;?]*[ -/]*[@-~]|\][^\x07]*(?:\x07|\x1b\\))")

CLI_ENV: dict[str, str] = {
    "NO_COLOR": "1",
    "TERM": "dumb",
    "COLUMNS": "200",
    "_TYPER_FORCE_DISABLE_TERMINAL": "1",
}


def strip_ansi(text: str) -> str:
    """Remove ANSI escape codes (colour, cursor, OSC links) from text."""
    return ANSI_RE.sub("", text)


@dataclass
class CliResult:
    exit_code: int
    output: str
    stdout: str
    stderr: str
    exception: BaseException | None = None


def run_cli(
    args: list[str],
    *,
    env: dict[str, str] | None = None,
    input: str | None = None,
) -> CliResult:
    """Invoke the CLI with a stable, colour-free environment and clean output."""
    merged = dict(CLI_ENV)
    if env:
        merged.update(env)
    result = CliRunner().invoke(app, list(args), input=input, env=merged)
    output = strip_ansi(result.output)
    stdout = strip_ansi(getattr(result, "stdout", result.output))
    stderr = strip_ansi(getattr(result, "stderr", "") or "")
    return CliResult(
        exit_code=result.exit_code,
        output=output,
        stdout=stdout,
        stderr=stderr,
        exception=result.exception,
    )
