"""Item-level metrics with bootstrap confidence intervals.

An item is one ground-truth box. Hazard items are loose batteries and
battery-containing devices. Non-hazard items are lookalikes. Each item gets one
score: the highest detector score among hazard-class detections that overlap the
item box by at least ``iou_threshold``. Unmatched items score 0.

The default gauge is recall at a false-alarm budget: alerts on non-hazard items
per 1000 non-hazard items. For a budget b and n non-hazard items, at most
floor(b * n / 1000) non-hazard items may alert.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from sentinel.eval.manifest import FrameRecord
from sentinel.schemas import BBox, Detection, ItemType

HAZARD_ITEM_TYPES: frozenset[ItemType] = frozenset(
    {ItemType.LOOSE_BATTERY, ItemType.BATTERY_DEVICE}
)
HAZARD_CLASS_NAMES: tuple[str, ...] = tuple(t.value for t in HAZARD_ITEM_TYPES)
IOU_THRESHOLD = 0.5


@dataclass(frozen=True)
class ItemScore:
    item_id: str
    hazard: bool
    score: float


@dataclass(frozen=True)
class MetricResult:
    value: float | None
    ci_low: float | None
    ci_high: float | None
    n_hazards: int
    n_non_hazards: int
    allowed_alerts: int | None
    threshold: float | None
    available: bool
    reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def iou_xyxy(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    """Intersection over union of two pixel boxes in (x1, y1, x2, y2) order."""
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def _bbox_tuple(box: BBox) -> tuple[float, float, float, float]:
    return (box.x1, box.y1, box.x2, box.y2)


def score_frame_items(
    frame: FrameRecord,
    detections: Sequence[Detection],
    iou_threshold: float = IOU_THRESHOLD,
) -> list[ItemScore]:
    """Score every ground-truth item on one frame from the frame's detections."""
    hazard_detections = [d for d in detections if d.class_name in HAZARD_ITEM_TYPES]
    scores: list[ItemScore] = []
    for item in frame.items:
        best = 0.0
        for det in hazard_detections:
            if iou_xyxy(item.box, _bbox_tuple(det.bbox)) >= iou_threshold and det.score > best:
                best = det.score
        scores.append(
            ItemScore(item_id=item.item_id, hazard=item.cls in HAZARD_CLASS_NAMES, score=best)
        )
    return scores


def count_unmatched_hazard_detections(
    frame: FrameRecord,
    detections: Sequence[Detection],
    iou_threshold: float = IOU_THRESHOLD,
) -> int:
    """Count hazard-class detections that overlap no ground-truth item."""
    count = 0
    for det in detections:
        if det.class_name not in HAZARD_ITEM_TYPES:
            continue
        det_box = _bbox_tuple(det.bbox)
        best = max((iou_xyxy(item.box, det_box) for item in frame.items), default=0.0)
        if best < iou_threshold:
            count += 1
    return count


def _threshold_for_budget(non_hazard_scores: Sequence[float], allowed_alerts: int) -> float:
    """Pick a threshold (alert if score > threshold) that allows at most k false alerts."""
    ranked = sorted(non_hazard_scores, reverse=True)
    if not ranked:
        return 0.0
    if allowed_alerts <= 0:
        return float(ranked[0])
    if allowed_alerts >= len(ranked):
        return 0.0
    return float(ranked[allowed_alerts])


def _recall_with_allowed(
    hazard_scores: np.ndarray, non_hazard_scores: np.ndarray, allowed_alerts: int
) -> tuple[float, float]:
    threshold = _threshold_for_budget(non_hazard_scores.tolist(), allowed_alerts)
    recalled = int(np.sum(hazard_scores > threshold))
    return recalled / len(hazard_scores), threshold


def recall_at_budget(
    items: Sequence[ItemScore],
    budget_per_1000: int,
    n_boot: int = 1000,
    seed: int = 0,
) -> MetricResult:
    """Item-level recall at a false-alarm budget, with a bootstrap 95% CI."""
    if budget_per_1000 < 1:
        raise ValueError("budget_per_1000 must be at least 1")
    hazards = np.array([item.score for item in items if item.hazard], dtype=float)
    non_hazards = np.array([item.score for item in items if not item.hazard], dtype=float)
    n_hazards = int(hazards.size)
    n_non_hazards = int(non_hazards.size)
    if n_hazards == 0 or n_non_hazards == 0:
        reason = "need at least one hazard item and one non-hazard item"
        return MetricResult(
            value=None,
            ci_low=None,
            ci_high=None,
            n_hazards=n_hazards,
            n_non_hazards=n_non_hazards,
            allowed_alerts=None,
            threshold=None,
            available=False,
            reason=reason,
        )
    allowed = int(math.floor(budget_per_1000 * n_non_hazards / 1000.0))
    value, threshold = _recall_with_allowed(hazards, non_hazards, allowed)
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=float)
    for index in range(n_boot):
        sample_hazards = rng.choice(hazards, size=n_hazards, replace=True)
        sample_non_hazards = rng.choice(non_hazards, size=n_non_hazards, replace=True)
        boots[index], _ = _recall_with_allowed(sample_hazards, sample_non_hazards, allowed)
    ci_low, ci_high = np.percentile(boots, [2.5, 97.5])
    return MetricResult(
        value=float(value),
        ci_low=float(ci_low),
        ci_high=float(ci_high),
        n_hazards=n_hazards,
        n_non_hazards=n_non_hazards,
        allowed_alerts=allowed,
        threshold=float(threshold),
        available=True,
        reason=None,
    )


def recall_at_threshold(
    items: Sequence[ItemScore],
    threshold: float,
    n_boot: int = 1000,
    seed: int = 0,
) -> MetricResult:
    """Item-level recall at a fixed score threshold, with a bootstrap 95% CI."""
    hazards = np.array([item.score for item in items if item.hazard], dtype=float)
    non_hazards = np.array([item.score for item in items if not item.hazard], dtype=float)
    n_hazards = int(hazards.size)
    n_non_hazards = int(non_hazards.size)
    if n_hazards == 0:
        return MetricResult(
            value=None,
            ci_low=None,
            ci_high=None,
            n_hazards=0,
            n_non_hazards=n_non_hazards,
            allowed_alerts=None,
            threshold=float(threshold),
            available=False,
            reason="need at least one hazard item",
        )
    value = float(np.mean(hazards > threshold))
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=float)
    for index in range(n_boot):
        sample = rng.choice(hazards, size=n_hazards, replace=True)
        boots[index] = float(np.mean(sample > threshold))
    ci_low, ci_high = np.percentile(boots, [2.5, 97.5])
    return MetricResult(
        value=value,
        ci_low=float(ci_low),
        ci_high=float(ci_high),
        n_hazards=n_hazards,
        n_non_hazards=n_non_hazards,
        allowed_alerts=None,
        threshold=float(threshold),
        available=True,
        reason=None,
    )
