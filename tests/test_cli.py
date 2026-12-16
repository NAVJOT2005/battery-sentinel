from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from PIL import Image
from typer.testing import CliRunner

from sentinel.cli import app

runner = CliRunner()
REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "default.yaml"


def test_config_check_passes_on_default_config() -> None:
    result = runner.invoke(app, ["config-check", "--config", str(DEFAULT_CONFIG)])
    assert result.exit_code == 0, result.output
    assert "detector.conf_threshold" in result.output
    assert "eval.n_boot" in result.output


def test_startup_check_prints_provider_presence_not_values(monkeypatch, tmp_path: Path) -> None:
    secret = "gsk_this-value-must-never-print"
    monkeypatch.delenv("SENTINEL_SKIP_ENV_CHECK", raising=False)
    monkeypatch.setenv("SENTINEL_CONFIG", str(DEFAULT_CONFIG))
    monkeypatch.setenv("GROQ_API_KEY", secret)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("SENTINEL_GROQ_MODEL", raising=False)
    result = runner.invoke(app, ["config-check", "--config", str(DEFAULT_CONFIG)])
    assert result.exit_code == 0, result.output
    assert "groq: key=present" in result.output
    assert "gemini: key=absent" in result.output
    assert "ollama: key=n/a" in result.output
    assert secret not in result.output
    assert "gsk_" not in result.output


def test_config_check_fails_on_bad_config(tmp_path: Path) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text("verify:\n  trigger_low: 0.9\n  trigger_high: 0.1\n", encoding="utf-8")
    result = runner.invoke(app, ["config-check", "--config", str(bad)])
    assert result.exit_code != 0


def test_sources_run_reads_sample_images(tmp_path: Path) -> None:
    for index in range(3):
        Image.new("RGB", (16, 12), (10, 20, 30)).save(tmp_path / f"frame_{index}.png")
    config_file = tmp_path / "cfg.yaml"
    config_file.write_text(
        f"source:\n  kind: folder\n  path: {tmp_path.as_posix()}\n  session: smoke\n",
        encoding="utf-8",
    )
    result = runner.invoke(app, ["sources", "run", "--config", str(config_file)])
    assert result.exit_code == 0, result.output
    assert "3 frame(s) read" in result.output


def test_sources_run_fails_when_folder_is_missing(tmp_path: Path) -> None:
    config_file = tmp_path / "cfg.yaml"
    config_file.write_text(
        f"source:\n  kind: folder\n  path: {(tmp_path / 'nope').as_posix()}\n", encoding="utf-8"
    )
    result = runner.invoke(app, ["sources", "run", "--config", str(config_file)])
    assert result.exit_code == 1
    assert "source error" in result.output


def test_version() -> None:
    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0
    assert "battery-sentinel" in result.output


def test_module_invocation_prints_output() -> None:
    """python -m sentinel.cli must run the app, not just import it."""
    completed = subprocess.run(
        [sys.executable, "-m", "sentinel.cli", "--version"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert "battery-sentinel" in completed.stdout
