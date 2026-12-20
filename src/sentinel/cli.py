"""Command line interface (Typer + Rich)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from sentinel import __version__
from sentinel.config import Config
from sentinel.envcheck import format_provider_env_status, load_env_file, provider_env_status
from sentinel.eval.manifest import sha256_file
from sentinel.sources import build_source

app = typer.Typer(add_completion=False, help="Battery Sentinel: battery triage for waste streams.")
source_app = typer.Typer(help="Run a frame source without the detector.")
app.add_typer(source_app, name="sources")
eval_app = typer.Typer(help="Evaluation harness.")
app.add_typer(eval_app, name="eval")
live_app = typer.Typer(help="Live Tier 1: detector, tracker, one alert per item.")
app.add_typer(live_app, name="live")

console = Console()

DEFAULT_CONFIG = Path("configs/default.yaml")


def _version_callback(value: bool) -> None:
    if value:
        console.print(f"battery-sentinel {__version__}")
        raise typer.Exit()


def _startup_env_check() -> None:
    """Print which providers have a key present. Never print a value."""
    if os.environ.get("SENTINEL_SKIP_ENV_CHECK"):
        return
    config_path = Path(os.environ.get("SENTINEL_CONFIG", str(DEFAULT_CONFIG)))
    if not config_path.is_file():
        return
    try:
        cfg = Config.load(config_path)
    except Exception:  # noqa: BLE001 - the command itself reports config errors
        return
    console.print(format_provider_env_status(provider_env_status(cfg)), highlight=False)


@app.callback()
def main(
    version: Annotated[
        bool,
        typer.Option("--version", callback=_version_callback, is_eager=True, help="Show version."),
    ] = False,
) -> None:
    """Battery Sentinel command line."""
    _startup_env_check()


@app.command("config-check")
def config_check(
    config: Annotated[Path, typer.Option("--config", "-c", help="Path to a YAML config.")] = (
        DEFAULT_CONFIG
    ),
) -> None:
    """Validate a config file and print the resolved settings."""
    cfg = Config.load(config)
    statuses = {status.name: status for status in provider_env_status(cfg)}
    table = Table(title=f"config: {config}", show_header=True, header_style="bold")
    table.add_column("key")
    table.add_column("value")
    table.add_row("source.kind", cfg.source.kind)
    table.add_row("source.path", str(cfg.source.path))
    table.add_row("source.session", cfg.source.session)
    table.add_row("detector.kind", cfg.detector.kind)
    table.add_row("detector.model", str(cfg.detector.model))
    table.add_row("detector.conf_threshold", f"{cfg.detector.conf_threshold:.2f}")
    table.add_row("live.stride", str(cfg.live.stride))
    table.add_row("live.imgsz", str(cfg.live.imgsz))
    table.add_row("live.max_queue", str(cfg.live.max_queue))
    table.add_row("tracker.center_gate", f"{cfg.tracker.center_gate:.2f}")
    table.add_row("verify.enabled", str(cfg.verify.enabled))
    table.add_row(
        "verify.trigger_band",
        f"{cfg.verify.trigger_low:.2f}-{cfg.verify.trigger_high:.2f}",
    )
    table.add_row("verify.providers", " -> ".join(p.name for p in cfg.verify.providers))
    for provider in cfg.verify.providers:
        status = statuses[provider.name]
        if status.key_present is None:
            key_state = "key n/a"
        else:
            key_state = "key present" if status.key_present else "key absent"
        model_state = "model set" if status.model_present else "model unset"
        details = [
            f"model ${provider.model_env}",
            key_state,
            model_state,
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
    table.add_row("verify.verdict_timeout_s", f"{cfg.verify.verdict_timeout_s:.1f}")
    table.add_row(
        "verify.breaker",
        f"{cfg.verify.breaker.failures} failures, {cfg.verify.breaker.cooldown_s:.0f}s cooldown",
    )
    table.add_row("verify.crop.max_side_px", str(cfg.verify.crop.max_side_px))
    table.add_row("verify.hedge", str(cfg.verify.hedge))
    table.add_row("policy.false_alarm_budget", str(cfg.policy.false_alarm_budget))
    table.add_row("eval.n_boot", str(cfg.eval.n_boot))
    table.add_row("eval.seed", str(cfg.eval.seed))
    table.add_row("eval.budget_per", str(cfg.eval.budget_per))
    table.add_row("eval.budgets", ", ".join(f"{b:g}" for b in cfg.eval.budgets))
    table.add_row("eval.thresholds", ", ".join(f"{t:.2f}" for t in cfg.eval.thresholds))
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
        int | None,
        typer.Option("--n-boot", help="Bootstrap resamples. Default: eval.n_boot from config."),
    ] = None,
    seed: Annotated[
        int | None,
        typer.Option("--seed", help="Random seed for the bootstrap. Default: eval.seed."),
    ] = None,
    budget_per: Annotated[
        int | None,
        typer.Option(
            "--budget-per",
            help="False-alert budget unit: alerts per this many non-hazard items. "
            "Default: eval.budget_per.",
        ),
    ] = None,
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
    resolved_n_boot = cfg.eval.n_boot if n_boot is None else n_boot
    resolved_seed = cfg.eval.seed if seed is None else seed
    resolved_budget_per = cfg.eval.budget_per if budget_per is None else budget_per
    try:
        manifest_obj = load_manifest(manifest)
        detector = build_detector(cfg)
        budget = cfg.policy.false_alarm_budget
        budgets = tuple(sorted({*cfg.eval.budgets, budget}))
        detector_meta: dict[str, object] = {
            "kind": cfg.detector.kind,
            "model": cfg.detector.model,
            "conf_threshold": cfg.detector.conf_threshold,
            "classes": list(cfg.detector.classes),
            "prompts": cfg.detector.prompts,
        }
        if cfg.detector.model and Path(cfg.detector.model).is_file():
            detector_meta["weights_sha256"] = sha256_file(cfg.detector.model)
        report = evaluate_manifest(
            manifest_obj,
            data_root,
            detector,
            budgets=budgets,
            thresholds=cfg.eval.thresholds,
            budget_per=resolved_budget_per,
            n_boot=resolved_n_boot,
            seed=resolved_seed,
            kind=kind,
            detector_meta=detector_meta,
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
    for warning in report.get("warnings") or []:
        console.print(f"[yellow]warning:[/yellow] {warning}")


@eval_app.command("ablation")
def eval_ablation(
    manifest: Annotated[
        Path,
        typer.Option("--manifest", "-m", help="Held-out dataset manifest JSON."),
    ] = Path("eval/manifests/public_external_v0.json"),
    data_root: Annotated[
        Path,
        typer.Option("--data-root", help="Folder that manifest image paths are relative to."),
    ] = Path("data/external/battery_dice_toycars"),
    config: Annotated[
        Path, typer.Option("--config", "-c", help="Config with detector and verifier settings.")
    ] = (DEFAULT_CONFIG),
    out: Annotated[Path, typer.Option("--out", "-o", help="Report JSON path.")] = Path(
        "eval/reports/h1_ablation_v0.json"
    ),
    markdown: Annotated[
        Path | None, typer.Option("--markdown", help="Also write a Markdown summary here.")
    ] = None,
    provider: Annotated[
        str | None,
        typer.Option("--provider", help="Use only this provider name (default: router order)."),
    ] = None,
    max_items: Annotated[
        int, typer.Option("--max-items", help="Max inspect-band items to verify.")
    ] = 100,
    save_fixtures: Annotated[
        Path | None,
        typer.Option("--save-fixtures", help="Write recorded verifier replies as JSONL fixtures."),
    ] = None,
) -> None:
    """H1 ablation: detector-only vs detector + verifier on held-out inspect crops."""
    import json
    from datetime import UTC, datetime

    from sentinel.eval.ablation import (
        markdown_summary,
        record_verifier_verdicts,
        run_ablation,
        score_manifest_items,
        select_inspect_items,
        untested_report,
        verifier_source_label,
    )
    from sentinel.eval.manifest import load_manifest
    from sentinel.verify.fixtures import write_fixtures
    from sentinel.verify.prompt import PromptTemplate
    from sentinel.verify.providers import build_provider_clients
    from sentinel.verify.router import Router

    cfg = Config.load(config)
    manifest_obj = load_manifest(manifest)
    load_env_file(".env")
    clients, skipped = build_provider_clients(cfg.verify)
    if provider:
        clients = [client for client in clients if client.name == provider]
    prompt = PromptTemplate.load()

    def _finish(report: dict[str, object]) -> None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        if markdown is not None:
            markdown.parent.mkdir(parents=True, exist_ok=True)
            markdown.write_text(markdown_summary(report), encoding="utf-8")
        console.print(
            f"[green]ablation report written:[/green] {out} (status {report.get('status')})"
        )
        if report.get("reason"):
            console.print(f"reason: {report['reason']}")

    if not clients:
        reasons = "; ".join(str(item.get("reason", "")) for item in skipped) or "no provider"
        report = untested_report(
            manifest_name=manifest_obj.name,
            reason=(
                "H1 untested: no provider is configured. "
                f"Providers skipped: {reasons}. Set keys and model env vars, then re-run."
            ),
            dataset_notes=manifest_obj.notes,
        )
        _finish(report)
        return

    from sentinel.detect import build_detector

    detector = build_detector(cfg)
    items = score_manifest_items(manifest_obj, data_root, detector)
    selected, selection = select_inspect_items(
        items,
        trigger_low=cfg.verify.trigger_low,
        trigger_high=cfg.verify.trigger_high,
        max_items=max_items,
    )
    if not selected:
        report = untested_report(
            manifest_name=manifest_obj.name,
            reason="H1 untested: no items fall in the inspect band on this held-out set.",
            dataset_notes=manifest_obj.notes,
        )
        report["selection"] = selection
        _finish(report)
        return
    router = Router(
        clients,
        prompt=prompt,
        breaker=cfg.verify.breaker,
        retries=cfg.verify.retries,
        trigger_high=cfg.verify.trigger_high,
    )
    try:
        verdicts, fixtures, attempts = record_verifier_verdicts(
            selected,
            manifest_obj,
            data_root,
            router,
            prompt,
            max_side_px=cfg.verify.crop.max_side_px,
            recorded_at=datetime.now(UTC).isoformat(timespec="seconds"),
        )
    finally:
        router.close()
    if save_fixtures is not None:
        write_fixtures(fixtures, save_fixtures)
    usable = [entry for entry in verdicts.values() if entry.available]
    used = sorted({(entry.provider, entry.model) for entry in usable})
    n_hazards = sum(1 for item in items if item.hazard)
    report: dict[str, object] = {
        "schema_version": 1,
        "kind": "h1_ablation",
        "recorded_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "dataset": {
            "name": manifest_obj.name,
            "license": manifest_obj.license,
            "source": manifest_obj.source,
            "synthetic": manifest_obj.synthetic,
            "notes": manifest_obj.notes,
            "n_frames": len(manifest_obj.frames),
        },
        "detector": {
            "kind": cfg.detector.kind,
            "model": cfg.detector.model,
            "conf_threshold": cfg.detector.conf_threshold,
            "weights_sha256": (
                sha256_file(cfg.detector.model)
                if cfg.detector.model and Path(cfg.detector.model).is_file()
                else None
            ),
        },
        "prompt_version": prompt.version,
        "prompt_sha256": prompt.sha256,
        "provider": {
            "source": verifier_source_label(used),
            "used": [{"provider": name, "model": model} for name, model in used],
            "skipped": skipped,
            "n_selected": len(selected),
            "n_usable_verdicts": len(usable),
        },
        "selection": selection,
        "n": {
            "frames": len(manifest_obj.frames),
            "items": len(items),
            "hazard_items": n_hazards,
            "non_hazard_items": len(items) - n_hazards,
        },
        "budget_per": cfg.eval.budget_per,
        "n_boot": cfg.eval.n_boot,
        "seed": cfg.eval.seed,
    }
    if not usable:
        report.update(
            {
                "status": "untested",
                "reason": (
                    "H1 untested: no provider returned a usable verifier verdict "
                    "(not configured, auth error, timeout or schema failure)."
                ),
                "budgets": {},
                "warnings": [],
                "attempts": attempts[:5],
            }
        )
        _finish(report)
        return
    result = run_ablation(
        items,
        verdicts=verdicts,
        trigger_low=cfg.verify.trigger_low,
        trigger_high=cfg.verify.trigger_high,
        budgets=tuple(sorted({*cfg.eval.budgets, cfg.policy.false_alarm_budget})),
        budget_per=cfg.eval.budget_per,
        n_boot=cfg.eval.n_boot,
        seed=cfg.eval.seed,
    )
    report.update(result)
    report["n_items"] = len(items)
    if report.get("status") != "ok":
        report["attempts"] = attempts[:5]
    _finish(report)


@eval_app.command("html")
def eval_html(
    out: Annotated[Path, typer.Option("--out", "-o", help="Output HTML path.")] = Path(
        "eval/reports/eval_report.html"
    ),
    reports: Annotated[
        str | None,
        typer.Option(
            "--reports", help="Comma-separated report JSON paths (default: committed set)."
        ),
    ] = None,
) -> None:
    """Render a static HTML evaluation report from committed JSON reports."""
    from sentinel.eval.html_report import load_reports, render_eval_html

    default_paths = [
        "eval/reports/baseline_public_v0.json",
        "eval/reports/baseline_public_trained_v0.json",
        "eval/reports/baseline_compare_public_v0.json",
        "eval/reports/h1_ablation_v0.json",
        "eval/reports/bench_providers_v0.json",
    ]
    if reports:
        paths = [part.strip() for part in reports.split(",") if part.strip()]
    else:
        paths = default_paths
    loaded = load_reports(paths)
    if not loaded:
        console.print("[red]no reports found[/red]")
        raise typer.Exit(code=1)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_eval_html(loaded), encoding="utf-8")
    console.print(f"[green]static HTML report written:[/green] {out} ({len(loaded)} reports)")


@live_app.command("run")
def live_run(
    config: Annotated[Path, typer.Option("--config", "-c", help="Path to a YAML config.")] = (
        DEFAULT_CONFIG
    ),
    out_video: Annotated[
        Path | None, typer.Option("--out-video", help="Write an annotated MP4 stream here.")
    ] = None,
    out_events: Annotated[
        Path | None, typer.Option("--out-events", help="Write alerts as JSONL here.")
    ] = None,
    out_summary: Annotated[
        Path | None, typer.Option("--out-summary", help="Write the run summary JSON here.")
    ] = None,
    annotated_dir: Annotated[
        Path | None, typer.Option("--annotated-dir", help="Write annotated frames as PNGs here.")
    ] = None,
    contact_sheet: Annotated[
        Path | None, typer.Option("--contact-sheet", help="Write a grid of annotated frames here.")
    ] = None,
    show: Annotated[
        bool, typer.Option("--show", help="Open a preview window. Press q to stop.")
    ] = False,
    max_frames: Annotated[
        int | None, typer.Option("--max-frames", help="Stop after this many frames.")
    ] = None,
    out_review: Annotated[
        Path | None,
        typer.Option("--out-review", help="Write the review queue JSONL here."),
    ] = None,
    console_view: Annotated[
        bool,
        typer.Option("--console-view", help="Print a Rich view of tracks and verdicts."),
    ] = False,
) -> None:
    """Run Tier 1 on the configured source and print measured FPS."""
    from sentinel.live.runner import run_live

    cfg = Config.load(config)
    review_path = out_review
    if review_path is None:
        if out_events is not None:
            review_path = Path(out_events).with_name("review_queue.jsonl")
        elif out_summary is not None:
            review_path = Path(out_summary).with_name("review_queue.jsonl")
        elif out_video is not None:
            review_path = Path(out_video).with_name("review_queue.jsonl")
    try:
        stats = run_live(
            cfg,
            out_video=out_video,
            out_events=out_events,
            out_summary=out_summary,
            annotated_dir=annotated_dir,
            contact_sheet=contact_sheet,
            show=show,
            max_frames=max_frames,
            out_review=review_path,
            console_view=console_view,
        )
    except (FileNotFoundError, ValueError, ImportError, RuntimeError) as exc:
        console.print(f"[red]live error:[/red] {exc}")
        raise typer.Exit(code=1) from exc
    console.print(
        f"[green]{stats.frames} frame(s), {stats.tracks} track(s), {stats.alerts} alert(s)"
        f", {stats.fps:.2f} FPS[/green]"
    )
    if out_video is not None:
        console.print(f"annotated video: {out_video}")
    if out_events is not None:
        console.print(f"alerts JSONL: {out_events}")
    if out_summary is not None:
        console.print(f"summary: {out_summary}")
    if stats.review_queue is not None:
        console.print(f"review queue JSONL: {stats.review_queue}")


@live_app.command("replay")
def live_replay(
    session_dir: Annotated[
        Path, typer.Option("--session-dir", help="Capture session folder with images/.")
    ],
    config: Annotated[Path, typer.Option("--config", "-c", help="Path to a YAML config.")] = (
        DEFAULT_CONFIG
    ),
    out_dir: Annotated[
        Path | None,
        typer.Option("--out-dir", help="Output folder. Default: runs/replay/<session>."),
    ] = None,
    no_video: Annotated[
        bool, typer.Option("--no-video", help="Do not write annotated.mp4 (needs no OpenCV).")
    ] = False,
    annotated_dir: Annotated[
        Path | None, typer.Option("--annotated-dir", help="Also save annotated PNG frames here.")
    ] = None,
    contact_sheet: Annotated[
        Path | None, typer.Option("--contact-sheet", help="Write a grid of annotated frames here.")
    ] = None,
    video_fps: Annotated[
        float, typer.Option("--video-fps", help="FPS for the annotated replay video.")
    ] = 10.0,
    note: Annotated[
        str | None, typer.Option("--note", help="Optional note stored in summary.json.")
    ] = None,
    console_view: Annotated[
        bool,
        typer.Option("--console-view", help="Print a Rich view of tracks and verdicts."),
    ] = False,
) -> None:
    """Replay a recorded capture session deterministically."""
    from sentinel.live.runner import run_replay

    cfg = Config.load(config)
    target = out_dir if out_dir is not None else Path("runs") / "replay" / session_dir.name
    try:
        stats = run_replay(
            session_dir,
            cfg,
            target,
            annotated_video=not no_video,
            annotated_dir=annotated_dir,
            contact_sheet=contact_sheet,
            video_fps=video_fps,
            note=note,
            console_view=console_view,
        )
    except (FileNotFoundError, ValueError, ImportError, RuntimeError) as exc:
        console.print(f"[red]replay error:[/red] {exc}")
        raise typer.Exit(code=1) from exc
    console.print(
        f"[green]replay: {stats.frames} frame(s), {stats.tracks} track(s), "
        f"{stats.alerts} alert(s), {stats.fps:.2f} FPS[/green]"
    )
    console.print(f"alerts JSONL: {target / 'alerts.jsonl'}")
    console.print(f"summary: {target / 'summary.json'}")
    console.print(f"review queue JSONL: {target / 'review_queue.jsonl'}")
    if not no_video:
        console.print(f"annotated video: {target / 'annotated.mp4'}")


@app.command("gate")
def gate(
    baseline: Annotated[
        Path, typer.Option("--baseline", help="Committed baseline report JSON.")
    ] = Path("eval/baselines/main.json"),
    candidate: Annotated[
        Path, typer.Option("--candidate", help="Candidate report JSON to compare.")
    ] = Path("eval/reports/baseline_public_v0.json"),
    fixtures: Annotated[
        str | None,
        typer.Option("--fixtures", help="Comma-separated fixture JSONL paths (default: all)."),
    ] = None,
    budget: Annotated[str, typer.Option("--budget", help="Budget key in recall_at_budget.")] = "5",
    drop_limit: Annotated[
        float, typer.Option("--drop-limit", help="Allowed recall drop in points (0.03 = 3 points).")
    ] = 0.03,
) -> None:
    """Gate on committed reports, fixtures and smoke hashes. No network, no model."""
    from sentinel.eval.gate import run_gate

    fixture_paths = None
    if fixtures:
        fixture_paths = [part.strip() for part in fixtures.split(",") if part.strip()]
    result = run_gate(
        baseline,
        candidate,
        fixtures=fixture_paths,
        budget_key=budget,
        drop_limit=drop_limit,
    )
    for check in result.checks:
        mark = "[green]PASS[/green]" if check.passed else "[red]FAIL[/red]"
        console.print(f"{mark} {check.name}: {check.detail}")
    if result.passed:
        console.print("[green]gate passed[/green]")
    else:
        console.print("[red]gate failed[/red]")
        raise typer.Exit(code=1)


@app.command("provider-check")
def provider_check(
    config: Annotated[Path, typer.Option("--config", "-c", help="Path to a YAML config.")] = (
        DEFAULT_CONFIG
    ),
    list_models: Annotated[
        bool,
        typer.Option("--list-models", help="Also print the model IDs each provider lists."),
    ] = False,
    only: Annotated[
        str | None,
        typer.Option("--only", help="Comma-separated provider names to check (default: all)."),
    ] = None,
) -> None:
    """One minimal text-only call per provider. Prints status class and a hint, never a key."""
    from sentinel.verify.check import run_provider_check

    cfg = Config.load(config)
    load_env_file(".env")
    wanted = None
    if only:
        wanted = {item.strip() for item in only.split(",") if item.strip()}
    rows = run_provider_check(cfg.verify, list_models=list_models, only=wanted)
    table = Table(title="provider check (text only, no image)", header_style="bold")
    table.add_column("provider")
    table.add_column("model")
    table.add_column("status")
    table.add_column("hint")
    if list_models:
        table.add_column("model IDs")
    for row in rows:
        cells = [row.name, row.model or "n/a", row.status, row.hint]
        if list_models:
            shown = ", ".join(row.models[:20]) if row.models else "n/a"
            if len(row.models) > 20:
                shown += f" (+{len(row.models) - 20} more)"
            cells.append(shown)
        table.add_row(*cells)
    console.print(table)
    console.print(
        "Keys are never printed. Status classes: ok, 401, 403, 429, timeout, error, not_configured."
    )


@app.command("bench-providers")
def bench_providers(
    config: Annotated[Path, typer.Option("--config", "-c", help="Path to a YAML config.")] = (
        DEFAULT_CONFIG
    ),
    public_manifest: Annotated[
        Path,
        typer.Option("--public-manifest", help="Committed public manifest with item boxes."),
    ] = Path("eval/manifests/public_external_v0.json"),
    data_root: Annotated[
        Path,
        typer.Option(
            "--data-root", help="Folder that public manifest image paths are relative to."
        ),
    ] = Path("data/external/battery_dice_toycars"),
    own_dir: Annotated[
        Path,
        typer.Option("--own-dir", help="Folder with own phone photos (crops as whole photos)."),
    ] = Path("samples/bench_own"),
    public_crops: Annotated[
        int | None,
        typer.Option(
            "--public-crops",
            help="Max public battery crops. Default: fill to --min-calls after own photos.",
        ),
    ] = None,
    own_limit: Annotated[
        int, typer.Option("--own-limit", help="How many own phone photos to use.")
    ] = 15,
    min_calls: Annotated[
        int,
        typer.Option(
            "--min-calls", help="Minimum calls per provider (30: below this p95 is not meaningful)."
        ),
    ] = 30,
    out: Annotated[Path, typer.Option("--out", help="Bench report JSON path.")] = Path(
        "eval/reports/bench_providers_v0.json"
    ),
    markdown: Annotated[
        Path | None, typer.Option("--markdown", help="Also write a Markdown summary here.")
    ] = None,
    save_fixtures: Annotated[
        Path | None,
        typer.Option("--save-fixtures", help="Write recorded provider replies as JSONL fixtures."),
    ] = None,
    only: Annotated[
        str | None,
        typer.Option("--only", help="Comma-separated provider names to bench (default: all)."),
    ] = None,
) -> None:
    """Send fixed crops to every configured provider; report latency and schema validity."""
    import json

    from sentinel.verify.bench import bench_to_markdown, run_bench, select_bench_crops
    from sentinel.verify.fixtures import write_fixtures
    from sentinel.verify.prompt import PromptTemplate
    from sentinel.verify.providers import build_provider_clients

    cfg = Config.load(config)
    load_env_file(".env")
    clients, skipped = build_provider_clients(cfg.verify)
    if only:
        wanted = {item.strip() for item in only.split(",") if item.strip()}
        clients = [client for client in clients if client.name in wanted]
        skipped = [item for item in skipped if item["name"] in wanted]
    prompt = PromptTemplate.load()
    try:
        crops, crops_summary = select_bench_crops(
            public_manifest,
            data_root,
            own_dir,
            public_limit=public_crops,
            own_limit=own_limit,
            min_calls=min_calls,
            max_side_px=cfg.verify.crop.max_side_px,
        )
    except FileNotFoundError as exc:
        console.print(f"[red]bench error:[/red] {exc}")
        raise typer.Exit(code=1) from exc
    if not crops:
        console.print("[red]bench error:[/red] no crops available (check data root and own dir)")
        raise typer.Exit(code=1)
    if len(crops) < min_calls:
        console.print(
            f"[red]bench error:[/red] need at least {min_calls} crops for {min_calls} calls "
            f"per provider; got {len(crops)}. Add photos to samples/bench_own/ or public data."
        )
        for note in crops_summary.get("notes") or []:
            console.print(f"  note: {note}")
        raise typer.Exit(code=1)
    report, entries = run_bench(
        clients,
        skipped,
        crops,
        prompt,
        retries=cfg.verify.retries,
        min_calls=min_calls,
    )
    report["crops"] = crops_summary
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if markdown is not None:
        markdown.parent.mkdir(parents=True, exist_ok=True)
        markdown.write_text(bench_to_markdown(report, crops_summary), encoding="utf-8")
    if save_fixtures is not None:
        write_fixtures(entries, save_fixtures)
    table = Table(title=f"provider bench: {len(crops)} crops", header_style="bold")
    for column in (
        "provider",
        "model",
        "status",
        "routable",
        "n",
        "p50 ms (n)",
        "p95 ms (n)",
        "ttv p50 (n)",
        "ttv p95 (n)",
        "schema",
        "error",
        "429",
    ):
        left = column in ("provider", "model", "status")
        table.add_column(column, justify="left" if left else "right")

    def _cell(value: object, digits: int = 1) -> str:
        if value is None:
            return "n/a"
        if isinstance(value, float):
            return f"{value:.{digits}f}"
        return str(value)

    def _lat(value: object, n: int) -> str:
        if value is None:
            return f"n/a (n={n})"
        return f"{_cell(value)} (n={n})"

    for row in report["providers"]:
        n = int(row["n_responses"])
        table.add_row(
            str(row["name"]),
            str(row["model"] or "n/a"),
            str(row["status"]),
            str(row.get("routable", False)),
            _cell(n),
            _lat(row["latency_ms_p50"], n),
            _lat(row["latency_ms_p95"], n),
            _lat(row["time_to_verdict_ms_p50"], n),
            _lat(row["time_to_verdict_ms_p95"], n),
            _cell(row["schema_valid_rate"], 3),
            _cell(row["error_rate"], 3),
            _cell(row["rate_limited_429_rate"], 3),
        )
    console.print(table)
    for row in report["providers"]:
        if row.get("note"):
            console.print(f"{row['name']}: {row['note']}")
    for warning in report.get("warnings") or []:
        console.print(f"[yellow]warning:[/yellow] {warning}")
    public_n = crops_summary["public_external"]
    own_n = crops_summary["own_photos"]
    console.print(
        f"[green]bench report written:[/green] {out} (public crops {public_n}, own photos {own_n})"
    )
    console.print("Latency and schema validity only. No accuracy numbers.")


if __name__ == "__main__":  # allow: python -m sentinel.cli
    app()
