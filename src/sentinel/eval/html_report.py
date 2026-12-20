"""Static HTML evaluation report from committed JSON reports.

No web server and no JavaScript. Every number comes from the input report
files. Missing or unknown report kinds are shown as a short note, not hidden.
"""

from __future__ import annotations

import html
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

REPORT_KINDS: tuple[tuple[str, str], ...] = (
    ("public_external_zero_shot_baseline", "Zero-shot baseline (public external proxy)"),
    ("public_external_trained_baseline", "Trained baseline (public external proxy)"),
    ("baseline_comparison", "Zero-shot vs trained comparison"),
    ("h1_ablation", "H1 ablation: detector only vs detector + verifier"),
    ("bench_providers", "Verifier provider bench"),
)


def _fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return html.escape(str(value))


def _table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    head = "".join(f"<th>{html.escape(str(cell))}</th>" for cell in headers)
    body = "".join(
        "<tr>" + "".join(f"<td>{_fmt(cell)}</td>" for cell in row) + "</tr>" for row in rows
    )
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def _definitions(pairs: Sequence[tuple[str, Any]]) -> str:
    rows = "".join(f"<dt>{html.escape(key)}</dt><dd>{_fmt(value)}</dd>" for key, value in pairs)
    return f"<dl>{rows}</dl>"


def _baseline_section(report: dict[str, Any]) -> str:
    dataset = report.get("dataset") or {}
    counts = report.get("n") or {}
    evaluation = report.get("evaluation") or {}
    detector = report.get("detector") or {}
    parts = [
        _definitions(
            [
                ("Dataset", dataset.get("name", "?")),
                ("Source", dataset.get("source", "?")),
                ("License", dataset.get("license", "?")),
                ("Detector", f"{detector.get('kind', '?')} / {detector.get('model', '?')}"),
                ("Weights SHA-256", detector.get("weights_sha256", "n/a")),
                ("Frames", counts.get("frames")),
                ("Items", counts.get("items")),
                ("Hazard items", counts.get("hazard_items")),
                ("Non-hazard items", counts.get("non_hazard_items")),
                (
                    "Granularity",
                    f"{evaluation.get('granularity', '?')} ({evaluation.get('tracking', '?')})",
                ),
                (
                    "Bootstrap",
                    f"{evaluation.get('n_boot')} resamples, seed {evaluation.get('seed')}",
                ),
                ("Minimum resolvable budget", evaluation.get("min_resolvable_budget")),
            ]
        )
    ]
    budgets = (report.get("metrics") or {}).get("recall_at_budget") or {}
    budget_rows = []
    for budget, entry in budgets.items():
        budget_rows.append(
            [
                budget,
                entry.get("available"),
                entry.get("threshold"),
                entry.get("value"),
                entry.get("ci_low"),
                entry.get("ci_high"),
                entry.get("n_hazards"),
                entry.get("n_non_hazards"),
            ]
        )
    parts.append("<h3>Recall at false-alarm budget</h3>")
    parts.append(
        _table(
            [
                "budget",
                "available",
                "threshold",
                "recall",
                "CI low",
                "CI high",
                "n hazard",
                "n non-hazard",
            ],
            budget_rows,
        )
    )
    thresholds = (report.get("metrics") or {}).get("recall_at_threshold") or {}
    threshold_rows = []
    for threshold, entry in thresholds.items():
        threshold_rows.append(
            [
                threshold,
                entry.get("available"),
                entry.get("value"),
                entry.get("ci_low"),
                entry.get("ci_high"),
                entry.get("precision"),
                entry.get("false_alerts"),
                entry.get("n_hazards"),
                entry.get("n_non_hazards"),
            ]
        )
    parts.append("<h3>Recall at fixed threshold</h3>")
    parts.append(
        _table(
            [
                "threshold",
                "available",
                "recall",
                "CI low",
                "CI high",
                "precision",
                "false alerts",
                "n hazard",
                "n non-hazard",
            ],
            threshold_rows,
        )
    )
    if dataset.get("notes"):
        parts.append(f"<p class='note'>{html.escape(str(dataset['notes']))}</p>")
    return "".join(parts)


def _comparison_section(report: dict[str, Any]) -> str:
    counts = report.get("n") or {}
    parts = [
        f"<p class='note'>{html.escape(str(report.get('caveat', '')))}</p>",
        _definitions(
            [
                ("Frames", counts.get("frames")),
                ("Items", counts.get("items")),
                ("Hazard items", counts.get("hazard_items")),
                ("Non-hazard items", counts.get("non_hazard_items")),
                ("Zero-shot detector", (report.get("zero_shot_detector") or {}).get("model", "?")),
                ("Trained detector", (report.get("trained_detector") or {}).get("model", "?")),
            ]
        ),
    ]
    budget_rows = []
    for budget, row in (report.get("budgets") or {}).items():
        for name in ("zero_shot", "trained"):
            entry = row[name]
            budget_rows.append(
                [
                    budget,
                    name,
                    entry.get("value"),
                    entry.get("ci_low"),
                    entry.get("ci_high"),
                    entry.get("threshold"),
                    entry.get("n_hazards"),
                    entry.get("n_non_hazards"),
                ]
            )
        budget_rows.append([budget, "delta", row.get("delta_recall"), None, None, None, None, None])
    parts.append("<h3>Recall at false-alarm budget</h3>")
    parts.append(
        _table(
            [
                "budget",
                "policy",
                "recall",
                "CI low",
                "CI high",
                "threshold",
                "n hazard",
                "n non-hazard",
            ],
            budget_rows,
        )
    )
    threshold_rows = []
    for threshold, row in (report.get("thresholds") or {}).items():
        for name in ("zero_shot", "trained"):
            entry = row[name]
            threshold_rows.append(
                [
                    threshold,
                    name,
                    entry.get("value"),
                    entry.get("precision"),
                    entry.get("false_alerts"),
                    entry.get("n_hazards"),
                    entry.get("n_non_hazards"),
                ]
            )
    if threshold_rows:
        parts.append("<h3>Recall at fixed threshold</h3>")
        parts.append(
            _table(
                [
                    "threshold",
                    "policy",
                    "recall",
                    "precision",
                    "false alerts",
                    "n hazard",
                    "n non-hazard",
                ],
                threshold_rows,
            )
        )
    return "".join(parts)


def _ablation_section(report: dict[str, Any]) -> str:
    provider = report.get("provider") or {}
    dataset = report.get("dataset") or {}
    parts = [
        _definitions(
            [
                ("Status", report.get("status", "unknown")),
                ("Reason", report.get("reason", "")),
                ("Dataset", dataset.get("name", "?")),
                ("Verifier source", provider.get("source", "n/a")),
                (
                    "Verifier models",
                    ", ".join(
                        f"{item.get('provider')} / {item.get('model')}"
                        for item in (provider.get("used") or [])
                    )
                    or "n/a",
                ),
                ("Inspect-band items selected", (report.get("selection") or {}).get("n_selected")),
            ]
        )
    ]
    if report.get("status") != "ok":
        parts.append(
            "<p class='note'>H1 is untested. No verifier verdicts were recorded, "
            "so no ablation numbers are reported and none are fabricated.</p>"
        )
        return "".join(parts)
    rows = []
    for budget, entry in (report.get("budgets") or {}).items():
        base = entry.get("detector_only") or {}
        rows.append(
            [
                budget,
                "detector only",
                base.get("recall"),
                base.get("threshold"),
                base.get("alerts_per_100_non_hazard"),
                None,
                None,
                None,
                None,
                None,
            ]
        )
        verifier = entry.get("with_verifier")
        if verifier:
            rows.append(
                [
                    budget,
                    "detector + verifier",
                    verifier.get("recall"),
                    verifier.get("threshold"),
                    verifier.get("alerts_per_100_non_hazard"),
                    verifier.get("inspect_rate"),
                    verifier.get("inspect_yield"),
                    verifier.get("provisional_alerts"),
                    verifier.get("retractions"),
                    verifier.get("timeouts"),
                ]
            )
    parts.append(
        _table(
            [
                "budget",
                "policy",
                "recall",
                "threshold",
                "alerts / 100 non-hazard",
                "inspect rate",
                "inspect yield",
                "provisional alerts",
                "retractions",
                "timeouts",
            ],
            rows,
        )
    )
    return "".join(parts)


def _bench_section(report: dict[str, Any]) -> str:
    rows = []
    for entry in report.get("providers") or []:
        rows.append(
            [
                entry.get("name"),
                entry.get("model"),
                entry.get("status"),
                entry.get("routable"),
                entry.get("n_attempted", entry.get("n_calls")),
                entry.get("latency_ms_p50"),
                entry.get("latency_ms_p95"),
                entry.get("schema_valid_rate"),
                entry.get("error_rate"),
                entry.get("rate_limited_429_rate"),
            ]
        )
    parts = [
        f"<p class='note'>{html.escape(str(report.get('note', '')))}</p>",
        _table(
            [
                "provider",
                "model",
                "status",
                "routable",
                "n",
                "latency p50 ms",
                "latency p95 ms",
                "schema valid rate",
                "error rate",
                "429 rate",
            ],
            rows,
        ),
    ]
    for warning in report.get("warnings") or []:
        parts.append(f"<p class='note'>warning: {html.escape(str(warning))}</p>")
    return "".join(parts)


def _section_body(report: dict[str, Any]) -> str:
    kind = str(report.get("kind", ""))
    if kind == "baseline_comparison":
        return _comparison_section(report)
    if kind == "h1_ablation":
        return _ablation_section(report)
    if kind == "bench_providers" or "providers" in report:
        return _bench_section(report)
    if "metrics" in report:
        return _baseline_section(report)
    return "<p class='note'>No renderer for this report kind.</p>"


def render_eval_html(
    reports: Sequence[tuple[str, dict[str, Any]]],
    *,
    title: str = "Battery Sentinel evaluation report",
) -> str:
    """Render a standalone HTML page from (title, report) pairs."""
    sections = []
    for section_title, report in reports:
        body = _section_body(report)
        warnings = report.get("warnings") or []
        warning_html = "".join(
            f"<p class='warn'>warning: {html.escape(str(item))}</p>" for item in warnings
        )
        sections.append(
            f"<section><h2>{html.escape(section_title)}</h2>{body}{warning_html}</section>"
        )
    style = (
        "body{font-family:system-ui,-apple-system,Segoe UI,sans-serif;max-width:960px;"
        "margin:2rem auto;padding:0 1rem;color:#1a1a1a;line-height:1.4}"
        "h1{font-size:1.6rem}h2{font-size:1.2rem;margin-top:2rem;border-bottom:1px solid #ddd}"
        "h3{font-size:1rem;margin-top:1.2rem}"
        "table{border-collapse:collapse;width:100%;font-size:.85rem;margin:.6rem 0}"
        "th,td{border:1px solid #ccc;padding:.3rem .45rem;text-align:left}"
        "th{background:#f2f2f2}dt{font-weight:600}dl{display:grid;"
        "grid-template-columns:max-content 1fr;gap:.2rem .8rem;font-size:.9rem}"
        "dd{margin:0}.note{color:#444;font-size:.85rem}.warn{color:#8a4b00;font-size:.85rem}"
    )
    body = "".join(sections) or "<p class='note'>No reports found.</p>"
    return (
        "<!DOCTYPE html>\n"
        "<html lang='en'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width, initial-scale=1'>"
        f"<title>{html.escape(title)}</title><style>{style}</style></head>"
        f"<body><h1>{html.escape(title)}</h1>"
        "<p class='note'>Static page generated from committed evaluation reports. "
        "No web server. Every number comes from the report files.</p>"
        f"{body}</body></html>\n"
    )


def load_reports(paths: Sequence[str | Path]) -> list[tuple[str, dict[str, Any]]]:
    """Load JSON reports, skipping missing files. Title comes from the report kind."""
    loaded: list[tuple[str, dict[str, Any]]] = []
    for raw_path in paths:
        path = Path(raw_path)
        if not path.is_file():
            continue
        report = json.loads(path.read_text(encoding="utf-8"))
        kind = str(report.get("kind", path.stem))
        title = dict(REPORT_KINDS).get(kind, kind)
        loaded.append((f"{title} ({path.name})", report))
    return loaded


__all__ = ["REPORT_KINDS", "load_reports", "render_eval_html"]
