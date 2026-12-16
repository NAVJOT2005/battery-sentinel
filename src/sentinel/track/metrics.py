"""Tracking metrics for synthetic motion tests and real session reports.

These metrics are item-level on processed frames:
- id switches: an item's matched track id changes from one matched frame to the next
- track fragmentation: number of distinct track ids matched to one item, minus one
- alerts per true item: alerts grouped by the item their track id mostly matches

They use the same truth boxes and track boxes as the evaluation harness. The
synthetic motion bench is the only current source of these numbers. Add the
same metrics to a report when own-capture ground truth exists.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from sentinel.eval.metrics import iou_xyxy
from sentinel.schemas import BBox, Track

MATCH_IOU = 0.3


def _box_tuple(box: BBox) -> tuple[float, float, float, float]:
    return (box.x1, box.y1, box.x2, box.y2)


def _as_bbox(value: BBox | tuple[float, float, float, float]) -> BBox:
    if isinstance(value, BBox):
        return value
    x1, y1, x2, y2 = value
    return BBox(x1=x1, y1=y1, x2=x2, y2=y2)


@dataclass(frozen=True)
class TruthItem:
    item_id: str
    cls: str
    box: tuple[float, float, float, float]

    @property
    def hazard(self) -> bool:
        return self.cls != "lookalike"

    def as_bbox(self) -> BBox:
        return _as_bbox(self.box)


@dataclass(frozen=True)
class FrameObservation:
    frame_id: int
    tracks: tuple[Track, ...]


@dataclass
class TrackingMetrics:
    n_items: int = 0
    n_hazard_items: int = 0
    n_non_hazard_items: int = 0
    id_switches: int = 0
    fragmented_items: int = 0
    extra_fragments: int = 0
    total_alerts: int = 0
    alerts_per_hazard_item: float | None = None
    false_alerts_on_non_hazard: int = 0
    max_alerts_on_one_item: int = 0
    per_item: dict[str, dict[str, Any]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_items": self.n_items,
            "n_hazard_items": self.n_hazard_items,
            "n_non_hazard_items": self.n_non_hazard_items,
            "id_switches": self.id_switches,
            "fragmented_items": self.fragmented_items,
            "extra_fragments": self.extra_fragments,
            "total_alerts": self.total_alerts,
            "alerts_per_hazard_item": self.alerts_per_hazard_item,
            "false_alerts_on_non_hazard": self.false_alerts_on_non_hazard,
            "max_alerts_on_one_item": self.max_alerts_on_one_item,
            "per_item": self.per_item,
        }


def evaluate_tracking(
    truth_by_frame: Mapping[int, Sequence[TruthItem]],
    observations: Sequence[FrameObservation],
    alert_track_ids: Sequence[int],
) -> TrackingMetrics:
    """Score track ids and alerts against true items. Deterministic."""
    item_meta: dict[str, TruthItem] = {}
    item_frames: dict[str, list[tuple[int, int]]] = {}
    track_counts: dict[str, Counter[int]] = {}

    for observation in observations:
        truth_items = truth_by_frame.get(observation.frame_id, ())
        for item in truth_items:
            item_meta[item.item_id] = item
            item_frames.setdefault(item.item_id, [])
            track_counts.setdefault(item.item_id, Counter())
        for item in truth_items:
            item_box = item.as_bbox()
            best_id: int | None = None
            best_iou = MATCH_IOU
            for track in observation.tracks:
                iou = iou_xyxy(_box_tuple(item_box), _box_tuple(track.bbox))
                if iou >= best_iou and (best_id is None or iou > best_iou):
                    best_id = track.track_id
                    best_iou = iou
            if best_id is not None:
                item_frames[item.item_id].append((observation.frame_id, best_id))
                track_counts[item.item_id][best_id] += 1

    metrics = TrackingMetrics()
    metrics.n_items = len(item_meta)
    metrics.n_hazard_items = sum(1 for item in item_meta.values() if item.hazard)
    metrics.n_non_hazard_items = metrics.n_items - metrics.n_hazard_items

    track_owner: dict[int, str] = {}
    for item_id, counts in track_counts.items():
        for track_id in counts:
            track_owner[track_id] = item_id
        matched = item_frames[item_id]
        switches = 0
        for previous, current in zip(matched, matched[1:], strict=False):
            if previous[1] != current[1]:
                switches += 1
        distinct = sorted({track_id for _, track_id in matched})
        extra = max(0, len(distinct) - 1)
        if extra > 0:
            metrics.fragmented_items += 1
        metrics.extra_fragments += extra
        metrics.id_switches += switches

    alerts_per_item: Counter[str] = Counter()
    unmatched_alerts = 0
    for track_id in alert_track_ids:
        owner = track_owner.get(track_id)
        if owner is None:
            unmatched_alerts += 1
            continue
        alerts_per_item[owner] += 1

    metrics.total_alerts = len(alert_track_ids)
    hazard_alerts = sum(
        count for item_id, count in alerts_per_item.items() if item_meta[item_id].hazard
    )
    non_hazard_alerts = sum(
        count for item_id, count in alerts_per_item.items() if not item_meta[item_id].hazard
    )
    if metrics.n_hazard_items:
        metrics.alerts_per_hazard_item = round(hazard_alerts / metrics.n_hazard_items, 4)
    metrics.false_alerts_on_non_hazard = non_hazard_alerts
    if alerts_per_item:
        metrics.max_alerts_on_one_item = max(alerts_per_item.values())

    for item_id in sorted(item_meta):
        item = item_meta[item_id]
        matched = item_frames[item_id]
        distinct = sorted({track_id for _, track_id in matched})
        metrics.per_item[item_id] = {
            "cls": item.cls,
            "hazard": item.hazard,
            "matched_frames": len(matched),
            "track_ids": distinct,
            "id_switches": sum(
                1 for a, b in zip(matched, matched[1:], strict=False) if a[1] != b[1]
            ),
            "fragments": max(0, len(distinct) - 1),
            "alerts": alerts_per_item.get(item_id, 0),
        }
    if unmatched_alerts:
        metrics.per_item["_unmatched_alerts"] = {
            "cls": "unknown",
            "hazard": False,
            "matched_frames": 0,
            "track_ids": [],
            "id_switches": 0,
            "fragments": 0,
            "alerts": unmatched_alerts,
        }
    return metrics
