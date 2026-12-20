"""Typed configuration loaded from YAML.

A config file is validated at load time, so a bad config fails before the camera
opens or a model loads. Model names and secrets come from here or the
environment; no defaults live in code.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from sentinel.schemas import ItemType, Verdict

SourceKind = Literal["folder", "video", "webcam"]
ProviderName = Literal["groq", "gemini", "ollama", "claude"]
ThinkingMode = Literal["off", "minimal"]
DetectorKind = Literal["yolo", "yoloworld"]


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
    kind: DetectorKind = "yolo"
    model: str | None = None
    conf_threshold: float = Field(default=0.35, ge=0.0, le=1.0)
    classes: tuple[str, ...] = ("loose_battery", "battery_device", "lookalike")
    # Open-vocabulary prompts for kind: yoloworld. Keys must be in classes.
    prompts: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _classes_valid(self) -> DetectorConfig:
        if not self.classes:
            raise ValueError("detector.classes must not be empty")
        if len(set(self.classes)) != len(self.classes):
            raise ValueError("detector.classes must not contain duplicates")
        allowed = {t.value for t in ItemType if t is not ItemType.UNKNOWN}
        unknown_classes = sorted(set(self.classes) - allowed)
        if unknown_classes:
            raise ValueError(f"detector.classes has unknown item types: {unknown_classes}")
        unknown_prompts = sorted(set(self.prompts) - set(self.classes))
        if unknown_prompts:
            raise ValueError(
                f"detector.prompts keys must be in detector.classes: {unknown_prompts}"
            )
        return self


class ProviderConfig(_Section):
    """One Tier-2 provider. Model, key and host names come from env vars, not code."""

    name: ProviderName
    model_env: str = Field(min_length=1)
    api_key_env: str | None = None
    host_env: str | None = None
    timeout_s: float = Field(default=8.0, gt=0.0)
    rpm: int = Field(default=20, ge=1)
    thinking: ThinkingMode = "off"
    keep_alive: str | None = None

    @model_validator(mode="after")
    def _provider_rules(self) -> ProviderConfig:
        if self.name == "ollama":
            if self.keep_alive is None:
                raise ValueError("the ollama provider needs keep_alive (for example '30m')")
            if self.api_key_env is not None:
                raise ValueError("the ollama provider does not use api_key_env")
        else:
            if self.keep_alive is not None:
                raise ValueError("keep_alive is only valid for the ollama provider")
            if self.api_key_env is None:
                raise ValueError(f"provider '{self.name}' needs api_key_env")
        return self

    def resolved_model(self, environ: Mapping[str, str] | None = None) -> str:
        """Return the model name from the env var named by ``model_env``."""
        env = os.environ if environ is None else environ
        value = (env.get(self.model_env) or "").strip()
        if not value:
            raise ValueError(
                f"environment variable {self.model_env} is not set "
                f"(needed for provider '{self.name}')"
            )
        return value


class BreakerConfig(_Section):
    failures: int = Field(default=3, ge=1)
    cooldown_s: float = Field(default=30.0, ge=0.0)


class CropConfig(_Section):
    max_side_px: int = Field(default=512, ge=32)


class TrackerConfig(_Section):
    """Tier-1 tracker settings. One track gives at most one alert."""

    iou_threshold: float = Field(default=0.3, gt=0.0, le=1.0)
    max_age: int = Field(default=30, ge=0)
    duplicate_iou: float = Field(default=0.7, gt=0.0, le=1.0)
    # Constant-velocity prediction plus a centre-distance gate in box widths.
    # 0 disables the gate (IoU matching only).
    center_gate: float = Field(default=3.0, ge=0.0, le=20.0)

    @model_validator(mode="after")
    def _tracker_rules(self) -> TrackerConfig:
        if self.duplicate_iou < self.iou_threshold:
            raise ValueError("tracker.duplicate_iou must be >= tracker.iou_threshold")
        return self


class LiveConfig(_Section):
    """Live processing speed knobs.

    stride: process every Nth frame from the source.
    imgsz: detector input size.
    max_queue: bound of the verifier worker queue (P3).
    """

    stride: int = Field(default=1, ge=1)
    imgsz: int = Field(default=640, ge=32)
    max_queue: int = Field(default=4, ge=1)


def default_providers() -> tuple[ProviderConfig, ...]:
    """Starting order groq -> gemini -> ollama. The bench decides the final order."""
    return (
        ProviderConfig(
            name="groq",
            model_env="SENTINEL_GROQ_MODEL",
            api_key_env="GROQ_API_KEY",
            timeout_s=8.0,
            rpm=20,
            thinking="off",
        ),
        ProviderConfig(
            name="gemini",
            model_env="SENTINEL_GEMINI_MODEL",
            api_key_env="GEMINI_API_KEY",
            timeout_s=8.0,
            rpm=10,
            thinking="off",
        ),
        ProviderConfig(
            name="ollama",
            model_env="SENTINEL_OLLAMA_MODEL",
            host_env="OLLAMA_HOST",
            timeout_s=8.0,
            rpm=60,
            thinking="off",
            keep_alive="30m",
        ),
    )


class VerifyConfig(_Section):
    enabled: bool = False
    trigger_low: float = Field(default=0.45, ge=0.0, le=1.0)
    trigger_high: float = Field(default=0.75, ge=0.0, le=1.0)
    providers: tuple[ProviderConfig, ...] = Field(default_factory=default_providers)
    retries: int = Field(default=1, ge=0, le=1)  # one repair retry on invalid JSON only
    # Eval scoring rule: score the final verdict, or the provisional state if no
    # verdict arrives within this timeout.
    verdict_timeout_s: float = Field(default=5.0, gt=0.0)
    cache_path: str = "data/vlm_cache"
    breaker: BreakerConfig = Field(default_factory=BreakerConfig)
    crop: CropConfig = Field(default_factory=CropConfig)
    hedge: bool = False

    @model_validator(mode="after")
    def _verify_rules(self) -> VerifyConfig:
        if self.trigger_low >= self.trigger_high:
            raise ValueError("verify.trigger_low must be less than verify.trigger_high")
        names = [provider.name for provider in self.providers]
        if len(names) != len(set(names)):
            raise ValueError("verify.providers must not repeat a provider")
        if self.enabled and not self.providers:
            raise ValueError("verify.enabled is true but verify.providers is empty")
        return self


class PolicyConfig(_Section):
    alert_verdicts: tuple[Verdict, ...] = (Verdict.BATTERY_VISIBLE, Verdict.LIKELY_CONTAINS)
    # Operating gauge: alerts per `eval.budget_per` non-hazard items.
    false_alarm_budget: float = Field(default=5.0, gt=0.0)
    review_queue_rate_per_minute: int = Field(default=10, ge=1)


class EvalConfig(_Section):
    """Evaluation settings. One source of truth for bootstrap and budget units."""

    n_boot: int = Field(default=2000, ge=1)
    seed: int = 0
    # False-alert budget unit: alerts on non-hazard items per this many items.
    budget_per: int = Field(default=100, ge=1)
    budgets: tuple[float, ...] = (0.5, 1.0, 2.0)
    thresholds: tuple[float, ...] = (0.25, 0.5)

    @model_validator(mode="after")
    def _eval_rules(self) -> EvalConfig:
        if not self.budgets or any(b <= 0 for b in self.budgets):
            raise ValueError("eval.budgets must be a non-empty list of positive budgets")
        if len(set(self.budgets)) != len(self.budgets):
            raise ValueError("eval.budgets must not contain duplicates")
        if not self.thresholds or any(t < 0 or t > 1 for t in self.thresholds):
            raise ValueError("eval.thresholds must be a non-empty list of scores in [0, 1]")
        if len(set(self.thresholds)) != len(self.thresholds):
            raise ValueError("eval.thresholds must not contain duplicates")
        return self


class StoreConfig(_Section):
    path: str = "data/events.sqlite"


class Config(_Section):
    source: SourceConfig = Field(default_factory=SourceConfig)
    detector: DetectorConfig = Field(default_factory=DetectorConfig)
    tracker: TrackerConfig = Field(default_factory=TrackerConfig)
    live: LiveConfig = Field(default_factory=LiveConfig)
    verify: VerifyConfig = Field(default_factory=VerifyConfig)
    policy: PolicyConfig = Field(default_factory=PolicyConfig)
    eval: EvalConfig = Field(default_factory=EvalConfig)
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
