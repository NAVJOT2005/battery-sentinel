"""Tier-1 engine: detector plus tracker, one alert per item.

The engine uses the detector interface only. The zero-shot YOLO-World detector
is a placeholder; trained weights drop in later through config
(``detector.kind: yolo`` and ``detector.model``).
"""

from __future__ import annotations

from dataclasses import dataclass, field

from sentinel.detect.base import Detector
from sentinel.schemas import Alert, Detection, ItemType, Track
from sentinel.sources.base import Frame
from sentinel.track.tracker import IouTracker

HAZARD_TYPES: frozenset[ItemType] = frozenset({ItemType.LOOSE_BATTERY, ItemType.BATTERY_DEVICE})


@dataclass(frozen=True)
class FrameResult:
    frame_id: int
    detections: tuple[Detection, ...]
    tracks: tuple[Track, ...]
    alerts: tuple[Alert, ...] = field(default_factory=tuple)


class Tier1Engine:
    """Run the detector and tracker on each frame. Raise one alert per track."""

    def __init__(
        self,
        detector: Detector,
        *,
        alert_threshold: float = 0.35,
        tracker: IouTracker | None = None,
    ) -> None:
        if alert_threshold < 0 or alert_threshold > 1:
            raise ValueError("alert_threshold must be in [0, 1]")
        self.detector = detector
        self.alert_threshold = alert_threshold
        self.tracker = tracker or IouTracker()
        self._alerted: set[int] = set()
        self._alerts: list[Alert] = []

    def process(self, frame: Frame) -> FrameResult:
        """Process one RGB frame. Return detections, tracks and new alerts."""
        detections = self.detector.predict(frame.image, frame_id=frame.frame_id)
        tracks = self.tracker.update(detections, frame.frame_id)
        new_alerts: list[Alert] = []
        for track in tracks:
            if track.track_id in self._alerted:
                continue
            if track.class_name not in HAZARD_TYPES:
                continue
            if track.best_score < self.alert_threshold:
                continue
            alert = Alert(
                alert_id=len(self._alerts),
                track_id=track.track_id,
                frame_id=frame.frame_id,
                timestamp=frame.timestamp,
                class_name=track.class_name,
                score=track.best_score,
                bbox=track.bbox,
            )
            self._alerts.append(alert)
            self._alerted.add(track.track_id)
            new_alerts.append(alert)
        return FrameResult(
            frame_id=frame.frame_id,
            detections=tuple(detections),
            tracks=tuple(tracks),
            alerts=tuple(new_alerts),
        )

    @property
    def alerts(self) -> list[Alert]:
        """Every alert raised so far, in order."""
        return list(self._alerts)

    def summary(self, frames: int) -> dict[str, int]:
        """Deterministic counts for this run."""
        return {
            "frames": frames,
            "tracks": len(self.tracker.history()),
            "alerts": len(self._alerts),
        }
