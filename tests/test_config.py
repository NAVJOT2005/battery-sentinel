from __future__ import annotations

import pytest
from pydantic import ValidationError

from sentinel.config import Config
from sentinel.schemas import Verdict

DEFAULT_CONFIG = "configs/default.yaml"


def test_load_default_config() -> None:
    cfg = Config.load(DEFAULT_CONFIG)
    assert cfg.source.kind == "folder"
    assert cfg.source.path == "samples/session_a"
    assert cfg.source.session == "session_a"
    assert cfg.detector.conf_threshold == pytest.approx(0.35)
    assert cfg.verify.providers == ("claude", "gemini", "ollama")
    assert cfg.policy.false_alarm_budget == 5
    assert cfg.store.path == "data/events.sqlite"


def test_missing_file_raises() -> None:
    with pytest.raises(FileNotFoundError):
        Config.load("configs/does-not-exist.yaml")


@pytest.mark.parametrize("kind", ["folder", "video"])
def test_file_source_without_path_is_rejected(kind: str) -> None:
    with pytest.raises(ValidationError, match="source.path is required"):
        Config.model_validate({"source": {"kind": kind, "path": None}})


def test_empty_config_uses_defaults() -> None:
    cfg = Config()
    assert cfg.source.kind == "folder"
    assert cfg.policy.alert_verdicts == (Verdict.BATTERY_VISIBLE, Verdict.LIKELY_CONTAINS)


def test_inverted_trigger_band_is_rejected() -> None:
    with pytest.raises(ValidationError, match="trigger_low"):
        Config.model_validate({"verify": {"trigger_low": 0.8, "trigger_high": 0.2}})


def test_unknown_key_is_rejected(tmp_path) -> None:
    config_file = tmp_path / "bad.yaml"
    config_file.write_text("detector:\n  conf_treshold: 0.5\n", encoding="utf-8")
    with pytest.raises(ValidationError):
        Config.load(config_file)


def test_confidence_must_be_a_probability() -> None:
    with pytest.raises(ValidationError):
        Config.model_validate({"detector": {"conf_threshold": 1.5}})
