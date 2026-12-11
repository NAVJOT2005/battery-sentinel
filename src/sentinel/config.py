"""Typed configuration loaded from YAML.

A config file is validated at load time, so a bad config fails before the camera
opens or a model loads. Model names and secrets come from here or the
environment; no defaults live in code.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from sentinel.schemas import Verdict

SourceKind = Literal["folder", "video", "webcam"]


class _Section(BaseModel):
    """Config sections reject unknown keys, so a typo in YAML fails at load time."""

    model_config = ConfigDict(extra="forbid")


class SourceConfig(_Section):
    kind: SourceKind = "folder"
    path: str | None = "samples/session_a"
    session: str = Field(default="default", min_length=1)
    fps: float = Field(default=0.0, ge=0.0)
    loop: bool = False
    camera_index: int = Field(default=0, ge=0)
    limit: int | None = Field(default=None, ge=1)

    @model_validator(mode="after")
    def _path_required(self) -> SourceConfig:
        if self.kind in ("folder", "video") and not self.path:
            raise ValueError(f"source.path is required when source.kind is '{self.kind}'")
        return self


class DetectorConfig(_Section):
    model: str | None = None
    conf_threshold: float = Field(default=0.35, ge=0.0, le=1.0)
    classes: tuple[str, ...] = ("loose_battery", "battery_device", "lookalike")


class VerifyConfig(_Section):
    enabled: bool = False
    trigger_low: float = Field(default=0.45, ge=0.0, le=1.0)
    trigger_high: float = Field(default=0.75, ge=0.0, le=1.0)
    providers: tuple[str, ...] = ("claude", "gemini", "ollama")
    timeout_s: float = Field(default=20.0, gt=0.0)
    retries: int = Field(default=1, ge=0, le=3)
    max_calls_per_minute: int = Field(default=30, ge=1)
    cache_path: str = "data/vlm_cache"

    @model_validator(mode="after")
    def _band_ordered(self) -> VerifyConfig:
        if self.trigger_low >= self.trigger_high:
            raise ValueError("verify.trigger_low must be less than verify.trigger_high")
        return self


class PolicyConfig(_Section):
    alert_verdicts: tuple[Verdict, ...] = (Verdict.BATTERY_VISIBLE, Verdict.LIKELY_CONTAINS)
    false_alarm_budget: int = Field(default=5, ge=1)
    review_queue_rate_per_minute: int = Field(default=10, ge=1)


class StoreConfig(_Section):
    path: str = "data/events.sqlite"


class Config(_Section):
    source: SourceConfig = Field(default_factory=SourceConfig)
    detector: DetectorConfig = Field(default_factory=DetectorConfig)
    verify: VerifyConfig = Field(default_factory=VerifyConfig)
    policy: PolicyConfig = Field(default_factory=PolicyConfig)
    store: StoreConfig = Field(default_factory=StoreConfig)

    @classmethod
    def load(cls, path: str | Path) -> Config:
        """Read and validate a YAML config file."""
        raw_path = Path(path)
        if not raw_path.exists():
            raise FileNotFoundError(f"config file not found: {raw_path}")
        data = yaml.safe_load(raw_path.read_text(encoding="utf-8")) or {}
        if not isinstance(data, dict):
            raise ValueError(f"config file must contain a mapping at the top level: {raw_path}")
        return cls.model_validate(data)
