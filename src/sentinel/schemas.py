"""Shared data contracts.

These models are the only way data moves between layers (source, detector,
tracker, verifier, policy, store). Field names match the verdict record in the
project brief so the SQLite log, the dashboard and the eval harness agree.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class Verdict(StrEnum):
    """The four outcomes. ``inspect`` is a first-class result, not a failure."""

    BATTERY_VISIBLE = "battery_visible"
    LIKELY_CONTAINS = "likely_contains"
    INSPECT = "inspect"
    CLEAR = "clear"


class ItemType(StrEnum):
    LOOSE_BATTERY = "loose_battery"
    BATTERY_DEVICE = "battery_device"
    LOOKALIKE = "lookalike"
    UNKNOWN = "unknown"


class BBox(BaseModel):
    """Pixel box in (x1, y1, x2, y2) order, image origin top-left."""

    model_config = ConfigDict(frozen=True)

    x1: float
    y1: float
    x2: float
    y2: float

    @field_validator("x2")
    @classmethod
    def _x2_after_x1(cls, value: float, info) -> float:  # type: ignore[no-untyped-def]
        x1 = info.data.get("x1")
        if x1 is not None and value <= x1:
            raise ValueError("x2 must be greater than x1")
        return value

    @field_validator("y2")
    @classmethod
    def _y2_after_y1(cls, value: float, info) -> float:  # type: ignore[no-untyped-def]
        y1 = info.data.get("y1")
        if y1 is not None and value <= y1:
            raise ValueError("y2 must be greater than y1")
        return value

    @property
    def width(self) -> float:
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        return self.y2 - self.y1


class Detection(BaseModel):
    """One detector output on one frame, before tracking."""

    class_name: ItemType
    score: float = Field(ge=0.0, le=1.0)
    bbox: BBox
    frame_id: int = Field(ge=0)


class Track(BaseModel):
    """One physical item followed across frames. One track gives at most one alert."""

    track_id: int = Field(ge=0)
    class_name: ItemType
    best_score: float = Field(ge=0.0, le=1.0)
    bbox: BBox
    first_frame: int = Field(ge=0)
    last_frame: int = Field(ge=0)
    frames_seen: int = Field(ge=1)

    @field_validator("last_frame")
    @classmethod
    def _last_after_first(cls, value: int, info) -> int:  # type: ignore[no-untyped-def]
        first = info.data.get("first_frame")
        if first is not None and value < first:
            raise ValueError("last_frame must be >= first_frame")
        return value


class Alert(BaseModel):
    """One Tier-1 pick alert. One track gives at most one alert."""

    alert_id: int = Field(ge=0)
    track_id: int = Field(ge=0)
    frame_id: int = Field(ge=0)
    timestamp: float = Field(ge=0.0)
    class_name: ItemType
    score: float = Field(ge=0.0, le=1.0)
    bbox: BBox


class VerifierOutput(BaseModel):
    """Tier 2 answer. Must validate or be rejected and retried."""

    verdict: Verdict
    item_type: ItemType
    evidence_visible: str = Field(description="What is actually visible in the crop, not inferred.")
    confidence: float = Field(ge=0.0, le=1.0)
    reason: str


class InspectEvent(BaseModel):
    """An inspect-band event: provisional at detection, final when a verdict arrives.

    ``time_to_verdict_ms`` is measured from the detection frame to the final
    verdict. One event is logged per transition.
    """

    track_id: int = Field(ge=0)
    frame_id: int = Field(ge=0)
    timestamp: float = Field(ge=0.0)
    status: Literal["provisional", "final"]
    verdict: Verdict
    item_type: ItemType = ItemType.UNKNOWN
    evidence_visible: str = ""
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    reason: str = ""
    detector_score: float = Field(default=0.0, ge=0.0, le=1.0)
    detector_class: ItemType = ItemType.UNKNOWN
    provider_used: str = ""
    model: str = ""
    latency_ms: float = Field(default=0.0, ge=0.0)
    time_to_verdict_ms: float = Field(default=0.0, ge=0.0)
    cache_hit: bool = False
    guardrail: str | None = None


class Tier1Summary(BaseModel):
    """Counts for one live or replay run."""

    frames: int = Field(ge=0)
    tracks: int = Field(ge=0)
    alerts: int = Field(ge=0)


class VerdictRecord(BaseModel):
    """The row the store writes and the dashboard reads."""

    track_id: int = Field(ge=0)
    timestamp: float = Field(ge=0.0, description="Unix epoch seconds.")
    verdict: Verdict
    item_type: ItemType
    evidence_visible: str
    confidence: float = Field(ge=0.0, le=1.0)
    detector_score: float = Field(ge=0.0, le=1.0)
    provider_used: str
    latency_ms: float = Field(ge=0.0)
    cache_hit: bool = False
    crop_path: str | None = None
