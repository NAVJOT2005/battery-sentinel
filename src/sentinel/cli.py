"""Command line interface (Typer + Rich)."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from sentinel import __version__
from sentinel.config import Config
from sentinel.sources import build_source

app = typer.Typer(add_completion=False, help="Battery Sentinel: battery triage for waste streams.")
source_app = typer.Typer(help="Run a frame source without the detector.")
app.add_typer(source_app, name="sources")

console = Console()

DEFAULT_CONFIG = Path("configs/default.yaml")


def _version_callback(value: bool) -> None:
    if value:
        console.print(f"battery-sentinel {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    version: Annotated[
        bool,
        typer.Option("--version", callback=_version_callback, is_eager=True, help="Show version."),
    ] = False,
) -> None:
    """Battery Sentinel command line."""


@app.command("config-check")
def config_check(
    config: Annotated[Path, typer.Option("--config", "-c", help="Path to a YAML config.")] = (
        DEFAULT_CONFIG
    ),
) -> None:
    """Validate a config file and print the resolved settings."""
    cfg = Config.load(config)
    table = Table(title=f"config: {config}", show_header=True, header_style="bold")
    table.add_column("key")
    table.add_column("value")
    table.add_row("source.kind", cfg.source.kind)
    table.add_row("source.path", str(cfg.source.path))
    table.add_row("source.session", cfg.source.session)
    table.add_row("detector.model", str(cfg.detector.model))
    table.add_row("detector.conf_threshold", f"{cfg.detector.conf_threshold:.2f}")
    table.add_row("verify.enabled", str(cfg.verify.enabled))
    table.add_row(
        "verify.trigger_band",
        f"{cfg.verify.trigger_low:.2f}-{cfg.verify.trigger_high:.2f}",
    )
    table.add_row("verify.providers", ", ".join(cfg.verify.providers))
    table.add_row("policy.false_alarm_budget", str(cfg.policy.false_alarm_budget))
    table.add_row("store.path", cfg.store.path)
    console.print(table)


@source_app.command("run")
def sources_run(
    config: Annotated[Path, typer.Option("--config", "-c", help="Path to a YAML config.")] = (
        DEFAULT_CONFIG
    ),
    limit: Annotated[
        int | None, typer.Option("--limit", "-n", help="Stop after this many frames.")
    ] = None,
) -> None:
    """Read frames from the configured source and print them. No model needed."""
    cfg = Config.load(config)
    if limit is not None:
        cfg.source.limit = limit

    table = Table(title=f"frames from {cfg.source.kind} source", header_style="bold")
    table.add_column("frame_id", justify="right")
    table.add_column("session")
    table.add_column("width x height")
    table.add_column("path")

    count = 0
    try:
        with build_source(cfg) as source:
            for frame in source.frames():
                count += 1
                if count <= 10:
                    table.add_row(
                        str(frame.frame_id),
                        frame.session,
                        f"{frame.width} x {frame.height}",
                        frame.path or "(camera)",
                    )
    except (FileNotFoundError, ValueError) as exc:
        console.print(f"[red]source error:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    if count == 0:
        console.print("[red]no frames read[/red]")
        raise typer.Exit(code=1)
    if count > 10:
        table.add_row("...", "", "", f"{count - 10} more frames")
    console.print(table)
    console.print(f"[green]{count} frame(s) read[/green]")


if __name__ == "__main__":  # allow: python -m sentinel.cli
    app()
