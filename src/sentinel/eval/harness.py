"""Evaluation harness v0: run a detector over a manifest and write a report.

Every number in a report comes from this module. Nothing is typed by hand.
A synthetic manifest is rejected: synthetic frames stay out of evaluation.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from sentinel.detect.base import Detector
from sentinel.eval.manifest import DatasetManifest, verify_manifest_files
from sentinel.eval.metrics import (
    HAZARD_CLASS_NAMES,
    IOU_THRESHOLD,
    ItemScore,
    count_unmatched_hazard_detections,
    recall_at_budget,
    recall_at_threshold,
    score_frame_items,
)

REPORT_SCHEMA_VERSION = 1
DEFAULT_BUDGETS: tuple[int, ...] = (1, 5, 10)
DEFAULT_THRESHOLDS: tuple[float, ...] = (0.25, 0.5)


class EvalError(RuntimeError):
    """The evaluation run is not valid, for example a synthetic manifest."""


def _fmt(value: float | None, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    return f"{value:.{digits}f}"


def _metric_markdown(result: dict[str, Any]) -> str:
    if not result.get("available"):
        return f"n/a ({result.get('reason')})"
    return f"{_fmt(result['value'])} (95% CI {_fmt(result['ci_low'])} to {_fmt(result['ci_high'])})"


def evaluate_manifest(
    manifest: DatasetManifest,
    root: str | Path,
    detector: Detector,
    *,
    budgets: tuple[int, ...] = DEFAULT_BUDGETS,
    thresholds: tuple[float, ...] = DEFAULT_THRESHOLDS,
    iou_threshold: float = IOU_THRESHOLD,
    n_boot: int = 1000,
    seed: int = 0,
    kind: str = "detector",
    detector_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate ``detector`` on every frame in ``manifest`` and return a report dict."""
    if manifest.synthetic:
        raise EvalError("manifest is synthetic: synthetic frames are kept out of evaluation")
    if not budgets:
        raise EvalError("at least one false-alarm budget is required")
    if n_boot < 1:
        raise EvalError("n_boot must be at least 1")
    verify_manifest_files(manifest, root)

    base = Path(root)
    items: list[ItemScore] = []
    total_detections = 0
    unmatched_detections = 0
    for index, frame in enumerate(manifest.frames):
        image_path = base / frame.image
        with Image.open(image_path) as handle:
            image = np.asarray(handle.convert("RGB"))
        detections = detector.predict(image, frame_id=index)
        total_detections += len(detections)
        items.extend(score_frame_items(frame, detections, iou_threshold))
        unmatched_detections += count_unmatched_hazard_detections(frame, detections, iou_threshold)

    n_hazards = sum(1 for item in items if item.hazard)
    budget_metrics = {
        str(budget): recall_at_budget(items, budget, n_boot=n_boot, seed=seed).to_dict()
        for budget in budgets
    }
    threshold_metrics = {
        f"{threshold:.2f}": recall_at_threshold(
            items, threshold, n_boot=n_boot, seed=seed
        ).to_dict()
        for threshold in thresholds
    }
    return {
        "schema_version": REPORT_SCHEMA_VERSION,
        "kind": kind,
        "dataset": {
            "name": manifest.name,
            "license": manifest.license,
            "source": manifest.source,
            "synthetic": manifest.synthetic,
            "classes": list(manifest.classes),
            "n_frames": len(manifest.frames),
            "n_sessions": len(manifest.sessions),
            "sessions": manifest.sessions,
            "notes": manifest.notes,
        },
        "detector": detector_meta or {},
        "evaluation": {
            "matching": (
                "item-level; one score per ground-truth box = highest hazard-class "
                "detection score with IoU >= iou_threshold"
            ),
            "iou_threshold": iou_threshold,
            "hazard_detector_classes": list(HAZARD_CLASS_NAMES),
            "false_alarm_budget_unit": "alerts on non-hazard items per 1000 non-hazard items",
            "n_boot": n_boot,
            "seed": seed,
        },
        "n": {
            "frames": len(manifest.frames),
            "sessions": len(manifest.sessions),
            "items": len(items),
            "hazard_items": n_hazards,
            "non_hazard_items": len(items) - n_hazards,
            "detections": total_detections,
            "unmatched_hazard_detections": unmatched_detections,
        },
        "metrics": {
            "recall_at_budget_per_1000": budget_metrics,
            "recall_at_threshold": threshold_metrics,
        },
    }


def write_report(report: dict[str, Any], path: str | Path) -> Path:
    import json

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    return out


def report_to_markdown(report: dict[str, Any]) -> str:
    """Render a report dict as a short Markdown summary. All numbers come from the report."""
    dataset = report["dataset"]
    counts = report["n"]
    detector = report.get("detector") or {}
    lines = [
        f"# Evaluation report: {dataset['name']}",
        "",
        f"- Kind: `{report['kind']}`",
        f"- License: {dataset['license']}",
        f"- Source: {dataset['source']}",
        f"- Detector: {detector.get('kind', '?')} / {detector.get('model', '?')} "
        f"(conf {detector.get('conf_threshold', '?')})",
        f"- Frames: {counts['frames']} in {counts['sessions']} session(s)",
        f"- Items: {counts['items']} "
        f"({counts['hazard_items']} hazard, {counts['non_hazard_items']} non-hazard)",
        f"- Detections: {counts['detections']} "
        f"({counts['unmatched_hazard_detections']} unmatched hazard-class)",
        "",
        "## Recall at false-alarm budget",
        "",
        "Budget unit: alerts on non-hazard items per 1000 non-hazard items.",
        "",
        "| budget | allowed alerts | threshold | recall | 95% CI | n hazard | n non-hazard |",
        "| ---: | ---: | ---: | --- | --- | ---: | ---: |",
    ]
    for budget, result in report["metrics"]["recall_at_budget_per_1000"].items():
        lines.append(
            f"| {budget} | {result.get('allowed_alerts', 'n/a')} | "
            f"{_fmt(result.get('threshold'))} | {_metric_markdown(result)} | "
            f"{result['n_hazards']} | {result['n_non_hazards']} |"
        )
    lines += [
        "",
        "## Recall at fixed threshold",
        "",
        "| threshold | recall | 95% CI | n hazard | n non-hazard |",
        "| ---: | --- | --- | ---: | ---: |",
    ]
    for threshold, result in report["metrics"]["recall_at_threshold"].items():
        lines.append(
            f"| {threshold} | {_metric_markdown(result)} | "
            f"{result['n_hazards']} | {result['n_non_hazards']} |"
        )
    if dataset.get("notes"):
        lines += ["", "## Notes", "", str(dataset["notes"])]
    lines.append("")
    return "\n".join(lines)
