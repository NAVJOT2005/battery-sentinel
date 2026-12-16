"""Simple deterministic IoU tracker for Tier 1.

Detections are matched to active tracks by overlap. One detection makes or
updates one track. A track keeps its id while it is seen at least every
``max_age`` frames. The engine uses track ids to raise one alert per item.

Overlapping detections in one frame are suppressed first (class-agnostic NMS),
so one physical item does not create two tracks and two alerts.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from sentinel.eval.metrics import iou_xyxy
from sentinel.schemas import BBox, Detection, Track


@dataclass
class _State:
    track_id: int
    class_name: object  # ItemType, kept loose to avoid an import cycle at runtime
    best_score: float
    bbox: BBox
    first_frame: int
    last_frame: int
    frames_seen: int = 1

    def to_track(self) -> Track:
        return Track(
            track_id=self.track_id,
            class_name=self.class_name,  # type: ignore[arg-type]
            best_score=self.best_score,
            bbox=self.bbox,
            first_frame=self.first_frame,
            last_frame=self.last_frame,
            frames_seen=self.frames_seen,
        )


def _box_tuple(box: BBox) -> tuple[float, float, float, float]:
    return (box.x1, box.y1, box.x2, box.y2)


def suppress_overlapping(detections: Sequence[Detection], iou_threshold: float) -> list[Detection]:
    """Greedy class-agnostic NMS in a deterministic order (highest score first)."""
    ordered = sorted(
        detections,
        key=lambda det: (
            -det.score,
            det.class_name.value,
            det.bbox.x1,
            det.bbox.y1,
            det.bbox.x2,
            det.bbox.y2,
        ),
    )
    kept: list[Detection] = []
    for det in ordered:
        if all(
            iou_xyxy(_box_tuple(det.bbox), _box_tuple(other.bbox)) < iou_threshold for other in kept
        ):
            kept.append(det)
    return kept


class IouTracker:
    """Track detections across frames and return the active tracks."""

    def __init__(
        self,
        iou_threshold: float = 0.3,
        max_age: int = 30,
        duplicate_iou: float = 0.7,
    ) -> None:
        if iou_threshold <= 0 or iou_threshold > 1:
            raise ValueError("iou_threshold must be in (0, 1]")
        if max_age < 0:
            raise ValueError("max_age must be >= 0")
        if duplicate_iou <= 0 or duplicate_iou > 1:
            raise ValueError("duplicate_iou must be in (0, 1]")
        self.iou_threshold = iou_threshold
        self.max_age = max_age
        self.duplicate_iou = duplicate_iou
        self._active: list[_State] = []
        self._history: dict[int, Track] = {}
        self._next_id = 0

    def update(self, detections: Sequence[Detection], frame_id: int) -> list[Track]:
        """Update tracks with one frame of detections and return active tracks."""
        filtered = suppress_overlapping(detections, self.duplicate_iou)
        pairs: list[tuple[float, int, int]] = []
        for track_index, state in enumerate(self._active):
            for det_index, det in enumerate(filtered):
                iou = iou_xyxy(_box_tuple(state.bbox), _box_tuple(det.bbox))
                if iou >= self.iou_threshold:
                    pairs.append((iou, track_index, det_index))
        pairs.sort(key=lambda item: (-item[0], item[1], item[2]))
        matched_tracks: set[int] = set()
        matched_dets: set[int] = set()
        for _iou, track_index, det_index in pairs:
            if track_index in matched_tracks or det_index in matched_dets:
                continue
            matched_tracks.add(track_index)
            matched_dets.add(det_index)
            state = self._active[track_index]
            det = filtered[det_index]
            state.bbox = det.bbox
            state.last_frame = frame_id
            state.frames_seen += 1
            if det.score > state.best_score:
                state.best_score = det.score
                state.class_name = det.class_name

        for det_index, det in enumerate(filtered):
            if det_index in matched_dets:
                continue
            state = _State(
                track_id=self._next_id,
                class_name=det.class_name,
                best_score=det.score,
                bbox=det.bbox,
                first_frame=frame_id,
                last_frame=frame_id,
            )
            self._next_id += 1
            self._active.append(state)

        kept: list[_State] = []
        for state in self._active:
            if frame_id - state.last_frame > self.max_age:
                continue
            kept.append(state)
            self._history[state.track_id] = state.to_track()
        self._active = sorted(kept, key=lambda state: state.track_id)
        return [state.to_track() for state in self._active]

    def history(self) -> list[Track]:
        """All tracks seen so far, newest state per track id."""
        return [self._history[track_id] for track_id in sorted(self._history)]
