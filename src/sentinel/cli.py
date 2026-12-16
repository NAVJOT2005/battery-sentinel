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
eval_app = typer.Typer(help="Evaluation harness.")
app.add_typer(eval_app, name="eval")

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
    table.add_row("detector.kind", cfg.detector.kind)
    table.add_row("detector.model", str(cfg.detector.model))
    table.add_row("detector.conf_threshold", f"{cfg.detector.conf_threshold:.2f}")
    table.add_row("verify.enabled", str(cfg.verify.enabled))
    table.add_row(
        "verify.trigger_band",
        f"{cfg.verify.trigger_low:.2f}-{cfg.verify.trigger_high:.2f}",
    )
    table.add_row("verify.providers", " -> ".join(p.name for p in cfg.verify.providers))
    for provider in cfg.verify.providers:
        details = [
            f"model ${provider.model_env}",
            f"timeout {provider.timeout_s:.1f}s",
            f"rpm {provider.rpm}",
            f"thinking {provider.thinking}",
        ]
        if provider.keep_alive is not None:
            details.append(f"keep_alive {provider.keep_alive}")
        if provider.host_env is not None:
            details.append(f"host ${provider.host_env}")
        table.add_row(f"  {provider.name}", ", ".join(details))
    table.add_row("verify.retries", str(cfg.verify.retries))
    table.add_row(
        "verify.breaker",
        f"{cfg.verify.breaker.failures} failures, {cfg.verify.breaker.cooldown_s:.0f}s cooldown",
    )
    table.add_row("verify.crop.max_side_px", str(cfg.verify.crop.max_side_px))
    table.add_row("verify.hedge", str(cfg.verify.hedge))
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


@eval_app.command("run")
def eval_run(
    manifest: Annotated[
        Path, typer.Option("--manifest", "-m", help="Path to a dataset manifest JSON.")
    ],
    data_root: Annotated[
        Path, typer.Option("--data-root", help="Folder that manifest image paths are relative to.")
    ],
    out: Annotated[Path, typer.Option("--out", "-o", help="Report JSON path.")],
    config: Annotated[
        Path, typer.Option("--config", "-c", help="Config with detector settings.")
    ] = (DEFAULT_CONFIG),
    kind: Annotated[str, typer.Option("--kind", help="Report label for the detector.")] = (
        "detector"
    ),
    n_boot: Annotated[
        int, typer.Option("--n-boot", help="Bootstrap resamples for the confidence intervals.")
    ] = 1000,
    seed: Annotated[int, typer.Option("--seed", help="Random seed for the bootstrap.")] = 0,
    markdown: Annotated[
        Path | None, typer.Option("--markdown", help="Also write a Markdown summary here.")
    ] = None,
) -> None:
    """Run the configured detector on a manifest and write an evaluation report."""
    from sentinel.detect import build_detector
    from sentinel.eval import (
        DatasetIntegrityError,
        EvalError,
        evaluate_manifest,
        load_manifest,
        write_report,
    )
    from sentinel.eval.harness import report_to_markdown

    cfg = Config.load(config)
    try:
        manifest_obj = load_manifest(manifest)
        detector = build_detector(cfg)
        budget = cfg.policy.false_alarm_budget
        budgets = tuple(sorted({1, 5, 10, budget}))
        report = evaluate_manifest(
            manifest_obj,
            data_root,
            detector,
            budgets=budgets,
            n_boot=n_boot,
            seed=seed,
            kind=kind,
            detector_meta={
                "kind": cfg.detector.kind,
                "model": cfg.detector.model,
                "conf_threshold": cfg.detector.conf_threshold,
                "classes": list(cfg.detector.classes),
                "prompts": cfg.detector.prompts,
            },
        )
    except (EvalError, DatasetIntegrityError, ValueError, FileNotFoundError) as exc:
        console.print(f"[red]eval error:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    write_report(report, out)
    if markdown is not None:
        markdown.parent.mkdir(parents=True, exist_ok=True)
        markdown.write_text(report_to_markdown(report), encoding="utf-8")
    counts = report["n"]
    console.print(
        f"[green]report written:[/green] {out} "
        f"({counts['items']} items: {counts['hazard_items']} hazard, "
        f"{counts['non_hazard_items']} non-hazard)"
    )


if __name__ == "__main__":  # allow: python -m sentinel.cli
    app()
