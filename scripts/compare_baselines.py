"""Compare the zero-shot baseline with the trained baseline on the same held-out frames.

Both reports must come from ``sentinel eval run`` on the same dataset manifest
with the same metric (item-level recall at false-alarm budget, image-cluster
bootstrap). Prints n beside every number and states that this is in-distribution
public data, not own-capture accuracy.

Usage:
    python scripts/compare_baselines.py \
        --zero-shot eval/reports/baseline_public_v0.json \
        --trained eval/reports/baseline_public_trained_v0.json \
        --out eval/reports/baseline_compare_public_v0.json \
        --markdown eval/reports/baseline_compare_public_v0.md
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

CAVEAT = (
    "In-distribution public external proxy data (same held-out frames as the "
    "zero-shot baseline). This is not own-capture accuracy."
)


def _metric_block(report: dict[str, Any], section: str) -> dict[str, Any]:
    metrics = report.get("metrics") or {}
    return metrics.get(section) or {}


def compare_reports(zero_shot: dict[str, Any], trained: dict[str, Any]) -> dict[str, Any]:
    """Compare two evaluation reports on the same dataset. Raises on mismatch."""
    zero_dataset = (zero_shot.get("dataset") or {}).get("name")
    trained_dataset = (trained.get("dataset") or {}).get("name")
    if zero_dataset != trained_dataset:
        raise ValueError(
            f"reports are from different datasets: {zero_dataset!r} vs {trained_dataset!r}"
        )
    zero_n = zero_shot.get("n") or {}
    trained_n = trained.get("n") or {}
    for key in ("frames", "items", "hazard_items", "non_hazard_items"):
        if zero_n.get(key) != trained_n.get(key):
            raise ValueError(
                f"reports have different n.{key}: {zero_n.get(key)} vs {trained_n.get(key)}"
            )
    budget_rows: dict[str, Any] = {}
    zero_budgets = _metric_block(zero_shot, "recall_at_budget")
    trained_budgets = _metric_block(trained, "recall_at_budget")
    for budget in sorted(set(zero_budgets) | set(trained_budgets), key=float):
        z = zero_budgets.get(budget) or {}
        t = trained_budgets.get(budget) or {}
        delta = None
        if (
            z.get("available")
            and t.get("available")
            and z.get("value") is not None
            and t.get("value") is not None
        ):
            delta = float(t["value"]) - float(z["value"])
        budget_rows[budget] = {
            "zero_shot": z,
            "trained": t,
            "delta_recall": delta,
        }
    threshold_rows: dict[str, Any] = {}
    zero_thresholds = _metric_block(zero_shot, "recall_at_threshold")
    trained_thresholds = _metric_block(trained, "recall_at_threshold")
    for threshold in sorted(set(zero_thresholds) | set(trained_thresholds), key=float):
        z = zero_thresholds.get(threshold) or {}
        t = trained_thresholds.get(threshold) or {}
        delta = None
        if (
            z.get("available")
            and t.get("available")
            and z.get("value") is not None
            and t.get("value") is not None
        ):
            delta = float(t["value"]) - float(z["value"])
        threshold_rows[threshold] = {
            "zero_shot": z,
            "trained": t,
            "delta_recall": delta,
        }
    return {
        "schema_version": 1,
        "kind": "baseline_comparison",
        "caveat": CAVEAT,
        "dataset": zero_shot.get("dataset"),
        "n": zero_n,
        "evaluation": zero_shot.get("evaluation"),
        "zero_shot_detector": zero_shot.get("detector"),
        "trained_detector": trained.get("detector"),
        "budgets": budget_rows,
        "thresholds": threshold_rows,
    }


def comparison_markdown(comparison: dict[str, Any]) -> str:
    lines = [
        "# Zero-shot vs trained baseline (held-out public external proxy)",
        "",
        f"- Caveat: {comparison['caveat']}",
        f"- Dataset: {(comparison.get('dataset') or {}).get('name', '?')}",
    ]
    counts = comparison.get("n") or {}
    lines.append(
        f"- n: {counts.get('frames')} frames, {counts.get('items')} items "
        f"({counts.get('hazard_items')} hazard, {counts.get('non_hazard_items')} non-hazard)"
    )
    zero_det = comparison.get("zero_shot_detector") or {}
    trained_det = comparison.get("trained_detector") or {}
    lines += [
        f"- Zero-shot detector: `{zero_det.get('kind', '?')}` / `{zero_det.get('model', '?')}` "
        f"(sha256 `{zero_det.get('weights_sha256', 'n/a')}`)",
        f"- Trained detector: `{trained_det.get('kind', '?')}` / `{trained_det.get('model', '?')}` "
        f"(sha256 `{trained_det.get('weights_sha256', 'n/a')}`)",
        "",
        "## Recall at false-alarm budget",
        "",
        "| budget | policy | recall | 95% CI | threshold | n hazard | n non-hazard |",
        "| ---: | --- | ---: | --- | ---: | ---: | ---: |",
    ]

    def _num(value: Any, digits: int = 3) -> str:
        if value is None:
            return "n/a"
        if isinstance(value, float):
            return f"{value:.{digits}f}"
        return str(value)

    def _row(budget: str, name: str, entry: dict[str, Any]) -> str:
        recall = _num(entry.get("value")) if entry.get("available") else "n/a"
        ci = (
            f"{_num(entry.get('ci_low'))} to {_num(entry.get('ci_high'))}"
            if entry.get("available")
            else "n/a"
        )
        return (
            f"| {budget} | {name} | {recall} | {ci} | {_num(entry.get('threshold'))} | "
            f"{entry.get('n_hazards', 'n/a')} | {entry.get('n_non_hazards', 'n/a')} |"
        )

    for budget, row in (comparison.get("budgets") or {}).items():
        lines.append(_row(budget, "zero-shot", row["zero_shot"]))
        lines.append(_row(budget, "trained", row["trained"]))
        lines.append(
            f"| {budget} | delta (trained - zero-shot) | {_num(row.get('delta_recall'))} | "
            "n/a | n/a | n/a | n/a |"
        )
    lines += [
        "",
        "## Recall at fixed threshold",
        "",
        "| threshold | policy | recall | 95% CI | precision | false alerts | n hazard | "
        "n non-hazard |",
        "| ---: | --- | ---: | --- | ---: | ---: | ---: | ---: |",
    ]
    for threshold, row in (comparison.get("thresholds") or {}).items():
        for name in ("zero_shot", "trained"):
            entry = row[name]
            recall = _num(entry.get("value")) if entry.get("available") else "n/a"
            ci = (
                f"{_num(entry.get('ci_low'))} to {_num(entry.get('ci_high'))}"
                if entry.get("available")
                else "n/a"
            )
            lines.append(
                f"| {threshold} | {name} | {recall} | {ci} | {_num(entry.get('precision'))} | "
                f"{entry.get('false_alerts', 'n/a')} | {entry.get('n_hazards', 'n/a')} | "
                f"{entry.get('n_non_hazards', 'n/a')} |"
            )
    lines.append("")
    return "\n".join(lines)


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--zero-shot", type=Path, default=Path("eval/reports/baseline_public_v0.json")
    )
    parser.add_argument("--trained", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--markdown", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    if not args.trained.is_file():
        raise SystemExit(f"trained report not found: {args.trained}")
    zero = json.loads(args.zero_shot.read_text(encoding="utf-8"))
    trained = json.loads(args.trained.read_text(encoding="utf-8"))
    comparison = compare_reports(zero, trained)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(comparison, indent=2) + "\n", encoding="utf-8")
    if args.markdown is not None:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_text(comparison_markdown(comparison), encoding="utf-8")
    print(f"comparison written: {args.out}")
    for budget, row in comparison["budgets"].items():
        z = row["zero_shot"].get("value")
        t = row["trained"].get("value")
        print(f"budget {budget}: zero-shot recall {z} vs trained recall {t}")
    print(CAVEAT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
