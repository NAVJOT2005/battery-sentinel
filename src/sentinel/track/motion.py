"""Synthetic moving-item scenario for the tracker motion bench.

Items move across a conveyor-like frame at a belt speed. The time step between
processed frames comes from a measured processing FPS and a frame stride, so the
test reflects the real speed of the live loop, not a slow 12-image slideshow.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from sentinel.schemas import BBox, Detection, ItemType
from sentinel.sources.base import Frame
from sentinel.track.metrics import TruthItem
from sentinel.track.tracker import IouTracker

DEFAULT_FRAME_WIDTH_PX = 1280
DEFAULT_FRAME_HEIGHT_PX = 720


@dataclass(frozen=True)
class MotionItemSpec:
    item_id: str
    cls: ItemType
    start_x: float  # left edge at frame 0, in pixels
    y: float
    width: float
    height: float


@dataclass
class MotionScenario:
    width: int
    height: int
    fps: float
    stride: int
    belt_speed_m_s: float
    frame_width_m: float
    step_px: float
    items: tuple[MotionItemSpec, ...]
    n_frames: int

    def truth_by_frame(self) -> dict[int, list[TruthItem]]:
        truth: dict[int, list[TruthItem]] = {}
        for frame_id in range(self.n_frames):
            rows: list[TruthItem] = []
            for item in self.items:
                x1 = item.start_x + frame_id * self.step_px
                x2 = x1 + item.width
                if x1 < 0 or x2 > self.width:
                    continue  # only fully visible items count, like a clean detector box
                y2 = item.y + item.height
                if y2 <= 0 or item.y >= self.height:
                    continue
                rows.append(
                    TruthItem(
                        item_id=item.item_id,
                        cls=item.cls.value,
                        box=(x1, item.y, x2, y2),
                    )
                )
            truth[frame_id] = rows
        return truth

    def frames(self) -> list[Frame]:
        frames: list[Frame] = []
        step_s = self.stride / self.fps if self.fps > 0 else 0.0
        for frame_id in range(self.n_frames):
            image = _blank_image(self.width, self.height)
            frames.append(
                Frame(
                    frame_id=frame_id,
                    timestamp=frame_id * step_s,
                    session="synthetic_motion",
                    image=image,
                    path=None,
                )
            )
        return frames


def _blank_image(width: int, height: int) -> np.ndarray:
    return np.zeros((height, width, 3), dtype=np.uint8)


class ScenarioDetector:
    """Perfect detector that returns the true fully-visible boxes on each frame."""

    classes = ("loose_battery", "battery_device", "lookalike")

    def __init__(self, scenario: MotionScenario, score: float = 0.9) -> None:
        self.truth = scenario.truth_by_frame()
        self.score = score

    def predict(self, image: np.ndarray, frame_id: int = 0) -> list[Detection]:
        detections: list[Detection] = []
        for item in self.truth.get(frame_id, []):
            x1, y1, x2, y2 = item.box
            detections.append(
                Detection(
                    class_name=ItemType(item.cls),
                    score=self.score,
                    bbox=BBox(x1=x1, y1=y1, x2=x2, y2=y2),
                    frame_id=frame_id,
                )
            )
        return detections


def make_motion_scenario(
    *,
    fps: float,
    stride: int,
    width: int = DEFAULT_FRAME_WIDTH_PX,
    height: int = DEFAULT_FRAME_HEIGHT_PX,
    belt_speed_m_s: float = 0.15,
    frame_width_m: float = 1.28,
    item_width: float = 100.0,
    item_height: float = 60.0,
    y: float = 330.0,
    spacing: float = 700.0,
    n_items: int = 3,
    margin: float = 40.0,
) -> MotionScenario:
    """Three items (two hazards, one lookalike by default) cross left to right."""
    if fps <= 0:
        raise ValueError("fps must be > 0")
    if stride < 1:
        raise ValueError("stride must be >= 1")
    if n_items < 1:
        raise ValueError("n_items must be >= 1")
    px_per_s = belt_speed_m_s / frame_width_m * width
    step_px = px_per_s / fps * stride
    if step_px <= 0:
        raise ValueError("step_px must be > 0")
    items: list[MotionItemSpec] = []
    for index in range(n_items):
        if index == n_items - 1 and n_items > 1:
            cls = ItemType.LOOKALIKE
            item_id = f"lookalike_{index}"
        else:
            cls = ItemType.LOOSE_BATTERY
            item_id = f"battery_{index}"
        items.append(
            MotionItemSpec(
                item_id=item_id,
                cls=cls,
                start_x=-item_width - index * spacing,
                y=y,
                width=item_width,
                height=item_height,
            )
        )
    travel = width + item_width + (n_items - 1) * spacing + 2 * margin
    n_frames = int(math.ceil(travel / step_px)) + 1
    return MotionScenario(
        width=width,
        height=height,
        fps=fps,
        stride=stride,
        belt_speed_m_s=belt_speed_m_s,
        frame_width_m=frame_width_m,
        step_px=step_px,
        items=tuple(items),
        n_frames=n_frames,
    )


def run_motion_scenario(scenario: MotionScenario, tracker: IouTracker) -> dict[str, object]:
    """Run the engine on the scenario and return tracking metrics plus alerts."""
    from sentinel.live.engine import Tier1Engine
    from sentinel.track.metrics import FrameObservation, evaluate_tracking

    detector = ScenarioDetector(scenario)
    engine = Tier1Engine(detector, alert_threshold=0.5, tracker=tracker)
    observations: list[FrameObservation] = []
    alert_track_ids: list[int] = []
    for frame in scenario.frames():
        result = engine.process(frame)
        observations.append(FrameObservation(frame.frame_id, result.tracks))
        alert_track_ids.extend(alert.track_id for alert in result.alerts)
    truth = scenario.truth_by_frame()
    metrics = evaluate_tracking(truth, observations, alert_track_ids)
    return {
        "metrics": metrics.to_dict(),
        "n_tracks": len(tracker.history()),
        "alert_track_ids": alert_track_ids,
    }


def default_tracker_from_config(config_path: str = "configs/live_zeroshot.yaml") -> IouTracker:
    """Build a tracker from a config file (uses the default if the file is missing)."""
    from pathlib import Path

    from sentinel.config import Config

    path = Path(config_path)
    cfg = Config.load(path) if path.is_file() else Config()
    return IouTracker(
        iou_threshold=cfg.tracker.iou_threshold,
        max_age=cfg.tracker.max_age,
        duplicate_iou=cfg.tracker.duplicate_iou,
        center_gate=cfg.tracker.center_gate,
    )


__all__: Sequence[str] = (
    "MotionItemSpec",
    "MotionScenario",
    "ScenarioDetector",
    "make_motion_scenario",
    "run_motion_scenario",
)
