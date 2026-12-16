"""Item-level metrics with cluster-bootstrap confidence intervals.

An item is one ground-truth box. Hazard items are loose batteries and
battery-containing devices. Non-hazard items are lookalikes. Each item gets one
score: the highest detector score among hazard-class detections that overlap the
item box by at least ``iou_threshold``. Unmatched items score 0.

The default gauge is recall at a false-alarm budget: alerts on non-hazard items
per ``per`` non-hazard items (default 100). For a budget b and n non-hazard
items, the expected alert count is b * n / per and at most floor(b * n / per)
non-hazard items may alert. If the expected count is below 1, the budget is
below the resolution of the data and a warning is recorded.

Confidence intervals use a cluster bootstrap: the resampling unit is the image
(all items in one image move together), not the box. Bootstrap resamples are
deterministic for a given seed.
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
DEFAULT_BUDGET_PER = 100
DEFAULT_N_BOOT = 2000


@dataclass(frozen=True)
class ItemScore:
    item_id: str
    hazard: bool
    score: float
    cluster: str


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
    n_clusters: int = 0
    expected_alerts: float | None = None
    below_resolution: bool = False
    warning: str | None = None
    precision: float | None = None
    false_alerts: int | None = None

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
    """Score every ground-truth item on one frame from the frame's detections.

    The cluster id is the image path, so bootstrap resampling keeps all items
    of one image together.
    """
    hazard_detections = [d for d in detections if d.class_name in HAZARD_ITEM_TYPES]
    scores: list[ItemScore] = []
    for item in frame.items:
        best = 0.0
        for det in hazard_detections:
            if iou_xyxy(item.box, _bbox_tuple(det.bbox)) >= iou_threshold and det.score > best:
                best = det.score
        scores.append(
            ItemScore(
                item_id=item.item_id,
                hazard=item.cls in HAZARD_CLASS_NAMES,
                score=best,
                cluster=frame.image,
            )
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


def minimum_resolvable_budget(n_non_hazards: int, per: int = DEFAULT_BUDGET_PER) -> float | None:
    """Smallest budget (per ``per`` non-hazard items) that allows 1 false alert."""
    if n_non_hazards <= 0 or per < 1:
        return None
    return per / n_non_hazards


def _budget_details(
    budget: float, n_non_hazards: int, per: int
) -> tuple[float, int, bool, str | None]:
    """Return (expected alerts, allowed alerts, below resolution, warning)."""
    expected = budget * n_non_hazards / per
    allowed = int(math.floor(expected))
    if expected < 1.0:
        min_budget = per / n_non_hazards
        warning = (
            f"budget {budget:g} per {per} non-hazard items allows {expected:.2f} expected "
            f"false alerts (fewer than 1). With {n_non_hazards} non-hazard items the minimum "
            f"resolvable budget is {min_budget:.2f} per {per} non-hazard items."
        )
        return expected, allowed, True, warning
    return expected, allowed, False, None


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
    if hazard_scores.size == 0:
        return 0.0, 0.0
    threshold = _threshold_for_budget(non_hazard_scores.tolist(), allowed_alerts)
    recalled = int(np.sum(hazard_scores > threshold))
    return recalled / hazard_scores.size, threshold


def _clusters(items: Sequence[ItemScore]) -> list[tuple[np.ndarray, np.ndarray]]:
    """Group item scores by cluster: (hazard scores, non-hazard scores)."""
    grouped: dict[str, tuple[list[float], list[float]]] = {}
    for item in items:
        hazards, non_hazards = grouped.setdefault(item.cluster, ([], []))
        if item.hazard:
            hazards.append(item.score)
        else:
            non_hazards.append(item.score)
    return [
        (np.array(hazards, dtype=float), np.array(non_hazards, dtype=float))
        for hazards, non_hazards in grouped.values()
    ]


def _boot_ci(
    clusters: list[tuple[np.ndarray, np.ndarray]],
    statistic: Any,
    n_boot: int,
    seed: int,
) -> tuple[float | None, float | None]:
    """Cluster bootstrap: resample images with replacement, not boxes."""
    n_clusters = len(clusters)
    if n_clusters == 0 or n_boot < 1:
        return None, None
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=float)
    for index in range(n_boot):
        picks = rng.integers(0, n_clusters, size=n_clusters)
        hazard_parts = [clusters[p][0] for p in picks if clusters[p][0].size]
        non_hazard_parts = [clusters[p][1] for p in picks if clusters[p][1].size]
        if not hazard_parts or not non_hazard_parts:
            boots[index] = np.nan
            continue
        boots[index] = statistic(
            np.concatenate(hazard_parts), np.concatenate(non_hazard_parts), picks, clusters
        )
    if np.all(np.isnan(boots)):
        return None, None
    ci_low, ci_high = np.nanpercentile(boots, [2.5, 97.5])
    return float(ci_low), float(ci_high)


def recall_at_budget(
    items: Sequence[ItemScore],
    budget: float,
    per: int = DEFAULT_BUDGET_PER,
    n_boot: int = DEFAULT_N_BOOT,
    seed: int = 0,
) -> MetricResult:
    """Item-level recall at a false-alarm budget, with a cluster-bootstrap 95% CI.

    ``budget`` is in alerts on non-hazard items per ``per`` non-hazard items.
    """
    if budget <= 0:
        raise ValueError("budget must be greater than 0")
    if per < 1:
        raise ValueError("per must be at least 1")
    hazards = np.array([item.score for item in items if item.hazard], dtype=float)
    non_hazards = np.array([item.score for item in items if not item.hazard], dtype=float)
    clusters = _clusters(items)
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
            n_clusters=len(clusters),
        )
    expected, allowed, below, warning = _budget_details(budget, n_non_hazards, per)
    value, threshold = _recall_with_allowed(hazards, non_hazards, allowed)

    def statistic(
        sample_hazards: np.ndarray,
        sample_non_hazards: np.ndarray,
        picks: np.ndarray,
        _clusters_ref: list[tuple[np.ndarray, np.ndarray]],
    ) -> float:
        # The budget scales with the resampled number of non-hazard items.
        sample_allowed = int(math.floor(budget * sample_non_hazards.size / per))
        recall, _ = _recall_with_allowed(sample_hazards, sample_non_hazards, sample_allowed)
        return recall

    ci_low, ci_high = _boot_ci(clusters, statistic, n_boot, seed)
    return MetricResult(
        value=float(value),
        ci_low=ci_low,
        ci_high=ci_high,
        n_hazards=n_hazards,
        n_non_hazards=n_non_hazards,
        allowed_alerts=allowed,
        threshold=float(threshold),
        available=True,
        reason=None,
        n_clusters=len(clusters),
        expected_alerts=float(expected),
        below_resolution=below,
        warning=warning,
    )


def recall_at_threshold(
    items: Sequence[ItemScore],
    threshold: float,
    n_boot: int = DEFAULT_N_BOOT,
    seed: int = 0,
) -> MetricResult:
    """Item-level recall, precision and false alerts at a fixed score threshold.

    The CI is a cluster bootstrap over images. Precision is TP / (TP + FP) over
    items; FP (false alerts) is the count of non-hazard items whose score is
    above the threshold.
    """
    hazards = np.array([item.score for item in items if item.hazard], dtype=float)
    non_hazards = np.array([item.score for item in items if not item.hazard], dtype=float)
    clusters = _clusters(items)
    n_hazards = int(hazards.size)
    n_non_hazards = int(non_hazards.size)
    true_positives = int(np.sum(hazards > threshold))
    false_alerts = int(np.sum(non_hazards > threshold))
    precision = (
        true_positives / (true_positives + false_alerts) if true_positives + false_alerts else None
    )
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
            n_clusters=len(clusters),
            precision=precision,
            false_alerts=false_alerts,
        )

    def statistic(
        sample_hazards: np.ndarray,
        _sample_non_hazards: np.ndarray,
        _picks: np.ndarray,
        _clusters_ref: list[tuple[np.ndarray, np.ndarray]],
    ) -> float:
        return float(np.mean(sample_hazards > threshold))

    value = float(true_positives / n_hazards)
    ci_low, ci_high = _boot_ci(clusters, statistic, n_boot, seed)
    return MetricResult(
        value=value,
        ci_low=ci_low,
        ci_high=ci_high,
        n_hazards=n_hazards,
        n_non_hazards=n_non_hazards,
        allowed_alerts=None,
        threshold=float(threshold),
        available=True,
        reason=None,
        n_clusters=len(clusters),
        precision=precision,
        false_alerts=false_alerts,
    )
