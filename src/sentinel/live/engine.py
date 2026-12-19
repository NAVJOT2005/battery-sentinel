"""Tier-1 engine: detector plus tracker, one alert per item.

The engine uses the detector interface only. The zero-shot YOLO-World detector
is a placeholder; trained weights drop in later through config
(``detector.kind: yolo`` and ``detector.model``).

When a verifier queue is attached, tracks in the inspect band raise a
provisional ``inspect`` event at once and submit a crop to the worker queue.
The frame loop never waits on the verifier. A final event is emitted when the
verdict arrives.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from sentinel.detect.base import Detector
from sentinel.schemas import Alert, Detection, InspectEvent, ItemType, Track, Verdict
from sentinel.sources.base import Frame
from sentinel.track.tracker import IouTracker
from sentinel.verify.crop import extract_crop
from sentinel.verify.queue import PRIORITY_HIGH, PRIORITY_LOW, VerifyTask

if TYPE_CHECKING:
    from sentinel.verify.queue import VerifyQueue

HAZARD_TYPES: frozenset[ItemType] = frozenset({ItemType.LOOSE_BATTERY, ItemType.BATTERY_DEVICE})
REVERIFY_SCORE_DELTA = 0.1


@dataclass(frozen=True)
class FrameResult:
    frame_id: int
    detections: tuple[Detection, ...]
    tracks: tuple[Track, ...]
    alerts: tuple[Alert, ...] = field(default_factory=tuple)
    events: tuple[InspectEvent, ...] = field(default_factory=tuple)


class Tier1Engine:
    """Run the detector and tracker on each frame. Raise one alert per track."""

    def __init__(
        self,
        detector: Detector,
        *,
        alert_threshold: float = 0.35,
        tracker: IouTracker | None = None,
        verify_queue: VerifyQueue | None = None,
        trigger_low: float | None = None,
        trigger_high: float | None = None,
        crop_max_side_px: int = 512,
    ) -> None:
        if alert_threshold < 0 or alert_threshold > 1:
            raise ValueError("alert_threshold must be in [0, 1]")
        if verify_queue is not None:
            if trigger_low is None or trigger_high is None:
                raise ValueError("verify_queue needs trigger_low and trigger_high")
            if not (0.0 <= trigger_low < trigger_high <= 1.0):
                raise ValueError("trigger_low and trigger_high must satisfy 0 <= low < high <= 1")
        self.detector = detector
        self.alert_threshold = alert_threshold
        self.tracker = tracker or IouTracker()
        self.verify_queue = verify_queue
        self.trigger_low = trigger_low
        self.trigger_high = trigger_high
        self.crop_max_side_px = crop_max_side_px
        self._alerted: set[int] = set()
        self._alerts: list[Alert] = []
        self._submitted: dict[int, tuple[float, str]] = {}
        self._events: list[InspectEvent] = []

    def _inspect_band(self, score: float) -> bool:
        if self.verify_queue is None or self.trigger_low is None or self.trigger_high is None:
            return False
        return self.trigger_low <= score < self.trigger_high

    def _poll_verify(self) -> list[InspectEvent]:
        if self.verify_queue is None:
            return []
        events: list[InspectEvent] = []
        for result in self.verify_queue.poll():
            outcome = result.outcome
            event = InspectEvent(
                track_id=result.track_id,
                frame_id=result.frame_id,
                timestamp=result.timestamp,
                status="final",
                verdict=outcome.verdict,
                item_type=outcome.item_type,
                evidence_visible=outcome.evidence_visible,
                confidence=outcome.confidence,
                reason=outcome.reason,
                detector_score=result.detector_score,
                detector_class=result.detector_class,
                provider_used=outcome.provider_used,
                model=outcome.model,
                latency_ms=outcome.latency_ms,
                time_to_verdict_ms=outcome.time_to_verdict_ms,
                cache_hit=outcome.cache_hit,
                guardrail=outcome.guardrail,
            )
            events.append(event)
            self._events.append(event)
        return events

    def process(self, frame: Frame) -> FrameResult:
        """Process one RGB frame. Return detections, tracks, alerts and events."""
        frame_started = time.monotonic()
        detections = self.detector.predict(frame.image, frame_id=frame.frame_id)
        tracks = self.tracker.update(detections, frame.frame_id)
        new_alerts: list[Alert] = []
        events: list[InspectEvent] = []
        for track in tracks:
            if (
                track.track_id not in self._alerted
                and track.class_name in HAZARD_TYPES
                and track.best_score >= self.alert_threshold
            ):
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
            if not self._inspect_band(track.best_score):
                continue
            previous = self._submitted.get(track.track_id)
            if previous is None:
                provisional = InspectEvent(
                    track_id=track.track_id,
                    frame_id=frame.frame_id,
                    timestamp=frame.timestamp,
                    status="provisional",
                    verdict=Verdict.INSPECT,
                    item_type=ItemType.UNKNOWN,
                    reason="inspect_band",
                    detector_score=track.best_score,
                    detector_class=track.class_name,
                )
                events.append(provisional)
                self._events.append(provisional)
            if previous is not None and track.best_score < previous[0] + REVERIFY_SCORE_DELTA:
                continue
            try:
                crop = extract_crop(frame.image, track.bbox, self.crop_max_side_px)
            except ValueError:
                continue
            if previous is not None and crop.crop_hash == previous[1]:
                continue
            midpoint = (self.trigger_low + self.trigger_high) / 2.0  # type: ignore[operator]
            priority = PRIORITY_HIGH if track.best_score >= midpoint else PRIORITY_LOW
            task = VerifyTask(
                request_id=self.verify_queue.next_request_id(),  # type: ignore[union-attr]
                track_id=track.track_id,
                frame_id=frame.frame_id,
                timestamp=frame.timestamp,
                crop=crop,
                detector_score=track.best_score,
                detector_class=track.class_name,
                detected_monotonic=frame_started,
                priority=priority,
            )
            self.verify_queue.submit(task)  # type: ignore[union-attr]
            self._submitted[track.track_id] = (track.best_score, crop.crop_hash)
        events.extend(self._poll_verify())
        return FrameResult(
            frame_id=frame.frame_id,
            detections=tuple(detections),
            tracks=tuple(tracks),
            alerts=tuple(new_alerts),
            events=tuple(events),
        )

    def drain_verify(self, timeout: float = 5.0) -> list[InspectEvent]:
        """Wait for queued verifier work and return the final events."""
        if self.verify_queue is None:
            return []
        self.verify_queue.wait_idle(timeout)
        return self._poll_verify()

    @property
    def alerts(self) -> list[Alert]:
        """Every alert raised so far, in order."""
        return list(self._alerts)

    @property
    def verify_events(self) -> list[InspectEvent]:
        """Every provisional and final inspect event so far, in order."""
        return list(self._events)

    def summary(self, frames: int) -> dict[str, int]:
        """Deterministic counts for this run."""
        return {
            "frames": frames,
            "tracks": len(self.tracker.history()),
            "alerts": len(self._alerts),
        }
