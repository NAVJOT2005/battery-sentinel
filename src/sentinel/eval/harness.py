"""Evaluation harness v0: run a detector over a manifest and write a report.

Every number in a report comes from this module. Nothing is typed by hand.
A synthetic manifest is rejected: synthetic frames stay out of evaluation.

This harness scores single images (image-level). It does not track items across
video frames. Confidence intervals come from a cluster bootstrap that resamples
images (all items in one image stay together), not boxes.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from sentinel.detect.base import Detector
from sentinel.eval.manifest import DatasetManifest, verify_manifest_files
from sentinel.eval.metrics import (
    DEFAULT_BUDGET_PER,
    DEFAULT_N_BOOT,
    HAZARD_CLASS_NAMES,
    IOU_THRESHOLD,
    ItemScore,
    count_unmatched_hazard_detections,
    minimum_resolvable_budget,
    recall_at_budget,
    recall_at_threshold,
    score_frame_items,
)

REPORT_SCHEMA_VERSION = 2
DEFAULT_BUDGETS: tuple[float, ...] = (0.5, 1.0, 2.0)
DEFAULT_THRESHOLDS: tuple[float, ...] = (0.25, 0.5)


class EvalError(RuntimeError):
    """The evaluation run is not valid, for example a synthetic manifest."""


def _fmt(value: float | None, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    return f"{value:.{digits}f}"


def _ci_text(result: dict[str, Any]) -> str:
    if result.get("ci_low") is None or result.get("ci_high") is None:
        return "n/a"
    return f"{_fmt(result['ci_low'])} to {_fmt(result['ci_high'])}"


def _budget_key(budget: float) -> str:
    return f"{budget:g}"


def evaluate_manifest(
    manifest: DatasetManifest,
    root: str | Path,
    detector: Detector,
    *,
    budgets: tuple[float, ...] = DEFAULT_BUDGETS,
    thresholds: tuple[float, ...] = DEFAULT_THRESHOLDS,
    budget_per: int = DEFAULT_BUDGET_PER,
    iou_threshold: float = IOU_THRESHOLD,
    n_boot: int = DEFAULT_N_BOOT,
    seed: int = 0,
    kind: str = "detector",
    detector_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate ``detector`` on every frame in ``manifest`` and return a report dict."""
    if manifest.synthetic:
        raise EvalError("manifest is synthetic: synthetic frames are kept out of evaluation")
    if not budgets:
        raise EvalError("at least one false-alarm budget is required")
    if budget_per < 1:
        raise EvalError("budget_per must be at least 1")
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
    n_non_hazards = len(items) - n_hazards
    min_budget = minimum_resolvable_budget(n_non_hazards, budget_per)
    budget_metrics = {
        _budget_key(budget): recall_at_budget(
            items, budget, per=budget_per, n_boot=n_boot, seed=seed
        ).to_dict()
        for budget in budgets
    }
    threshold_metrics = {
        f"{threshold:.2f}": recall_at_threshold(
            items, threshold, n_boot=n_boot, seed=seed
        ).to_dict()
        for threshold in thresholds
    }
    warnings = [
        result["warning"] for result in budget_metrics.values() if result.get("warning") is not None
    ]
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
            "granularity": "image-level",
            "tracking": "none: single images only, not tracked video",
            "bootstrap_unit": (
                "image cluster: all items in one image are resampled together; "
                "the resampling unit is the image, not the box"
            ),
            "iou_threshold": iou_threshold,
            "hazard_detector_classes": list(HAZARD_CLASS_NAMES),
            "false_alarm_budget_unit": (
                f"alerts on non-hazard items per {budget_per} non-hazard items"
            ),
            "false_alarm_budget_per": budget_per,
            "min_resolvable_budget": min_budget,
            "n_non_hazard": n_non_hazards,
            "n_boot": n_boot,
            "seed": seed,
        },
        "n": {
            "frames": len(manifest.frames),
            "sessions": len(manifest.sessions),
            "items": len(items),
            "hazard_items": n_hazards,
            "non_hazard_items": n_non_hazards,
            "detections": total_detections,
            "unmatched_hazard_detections": unmatched_detections,
        },
        "warnings": warnings,
        "metrics": {
            "recall_at_budget": budget_metrics,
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
    evaluation = report["evaluation"]
    detector = report.get("detector") or {}
    per = evaluation["false_alarm_budget_per"]
    min_budget = evaluation.get("min_resolvable_budget")
    min_budget_text = (
        f"{min_budget:.3f} false alerts per {per} non-hazard items"
        if min_budget is not None
        else "n/a (no non-hazard items)"
    )
    lines = [
        f"# Evaluation report: {dataset['name']}",
        "",
        f"- Kind: `{report['kind']}`",
        f"- License: {dataset['license']}",
        f"- Source: {dataset['source']}",
        f"- Detector: {detector.get('kind', '?')} / {detector.get('model', '?')} "
        f"(conf {detector.get('conf_threshold', '?')})",
        f"- Frames: {counts['frames']} in {counts['sessions']} session(s)",
        f"- Granularity: {evaluation['granularity']} ({evaluation['tracking']})",
        f"- Items: {counts['items']} "
        f"({counts['hazard_items']} hazard, {counts['non_hazard_items']} non-hazard)",
        f"- n_non_hazard: {evaluation['n_non_hazard']}",
        f"- Minimum resolvable budget: {min_budget_text}",
        f"- Bootstrap: {evaluation['n_boot']} resamples, seed {evaluation['seed']}, "
        f"unit = {evaluation['bootstrap_unit']}",
        f"- Detections: {counts['detections']} "
        f"({counts['unmatched_hazard_detections']} unmatched hazard-class)",
        "",
        "## Recall at false-alarm budget",
        "",
        f"Budget unit: {evaluation['false_alarm_budget_unit']}. "
        f"n_non_hazard = {evaluation['n_non_hazard']}. "
        f"Minimum resolvable budget = {min_budget_text}.",
        "",
        "| budget | expected alerts | allowed alerts | threshold | recall | 95% CI | "
        "n hazard | n non-hazard |",
        "| ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |",
    ]
    for budget, result in report["metrics"]["recall_at_budget"].items():
        marker = " *" if result.get("below_resolution") else ""
        recall = _fmt(result["value"]) if result.get("available") else "n/a"
        lines.append(
            f"| {budget}{marker} | {_fmt(result.get('expected_alerts'), 2)} | "
            f"{result.get('allowed_alerts', 'n/a')} | "
            f"{_fmt(result.get('threshold'))} | {recall} | {_ci_text(result)} | "
            f"{result['n_hazards']} | {result['n_non_hazards']} |"
        )
    if any(
        result.get("below_resolution") for result in report["metrics"]["recall_at_budget"].values()
    ):
        lines += [
            "",
            "* Budget below resolution: it allows fewer than 1 expected false alert on "
            "this dataset.",
        ]
    lines += [
        "",
        "## Recall at fixed threshold",
        "",
        "Precision and false alerts are item-level: false alerts are non-hazard items "
        "with a hazard-class score above the threshold.",
        "",
        "| threshold | recall | 95% CI | precision | false alerts | n hazard | n non-hazard |",
        "| ---: | ---: | --- | ---: | ---: | ---: | ---: |",
    ]
    for threshold, result in report["metrics"]["recall_at_threshold"].items():
        recall = _fmt(result["value"]) if result.get("available") else "n/a"
        lines.append(
            f"| {threshold} | {recall} | {_ci_text(result)} | "
            f"{_fmt(result.get('precision'))} | {result.get('false_alerts', 'n/a')} | "
            f"{result['n_hazards']} | {result['n_non_hazards']} |"
        )
    warnings = report.get("warnings") or []
    if warnings:
        lines += ["", "## Warnings", ""]
        lines += [f"- {warning}" for warning in warnings]
    if dataset.get("notes"):
        lines += ["", "## Notes", "", str(dataset["notes"])]
    lines.append("")
    return "\n".join(lines)
