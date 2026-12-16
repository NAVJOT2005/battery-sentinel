from __future__ import annotations

import pytest
from pydantic import ValidationError

from sentinel.config import Config, ProviderConfig
from sentinel.schemas import Verdict

DEFAULT_CONFIG = "configs/default.yaml"


def test_load_default_config() -> None:
    cfg = Config.load(DEFAULT_CONFIG)
    assert cfg.source.kind == "folder"
    assert cfg.source.path == "samples/session_a"
    assert cfg.source.session == "session_a"
    assert cfg.detector.conf_threshold == pytest.approx(0.35)
    assert [p.name for p in cfg.verify.providers] == ["groq", "gemini", "ollama"]
    assert cfg.verify.providers[0].model_env == "SENTINEL_GROQ_MODEL"
    assert cfg.verify.providers[0].api_key_env == "GROQ_API_KEY"
    assert cfg.verify.providers[2].keep_alive == "30m"
    assert cfg.verify.retries == 1
    assert cfg.verify.breaker.failures == 3
    assert cfg.verify.breaker.cooldown_s == pytest.approx(30.0)
    assert cfg.verify.crop.max_side_px == 512
    assert cfg.verify.hedge is False
    assert cfg.policy.false_alarm_budget == 5
    assert cfg.eval.n_boot == 2000
    assert cfg.eval.seed == 0
    assert cfg.eval.budget_per == 100
    assert cfg.eval.budgets == (0.5, 1.0, 2.0)
    assert cfg.eval.thresholds == (0.25, 0.5)
    assert cfg.tracker.iou_threshold == pytest.approx(0.3)
    assert cfg.tracker.max_age == 30
    assert cfg.tracker.duplicate_iou == pytest.approx(0.7)
    assert cfg.tracker.center_gate == pytest.approx(3.0)
    assert cfg.live.stride == 1
    assert cfg.live.imgsz == 640
    assert cfg.live.max_queue == 4
    assert cfg.store.path == "data/events.sqlite"


def test_live_config_validation() -> None:
    with pytest.raises(ValidationError):
        Config.model_validate({"live": {"stride": 0}})
    with pytest.raises(ValidationError):
        Config.model_validate({"live": {"imgsz": 8}})
    with pytest.raises(ValidationError):
        Config.model_validate({"live": {"max_queue": 0}})
    with pytest.raises(ValidationError):
        Config.model_validate({"tracker": {"center_gate": -1}})
    cfg = Config.model_validate({"live": {"stride": 3, "imgsz": 320, "max_queue": 8}})
    assert cfg.live.stride == 3
    assert cfg.live.imgsz == 320
    assert cfg.live.max_queue == 8


def test_tracker_config_validation() -> None:
    with pytest.raises(ValidationError, match="duplicate_iou"):
        Config.model_validate({"tracker": {"iou_threshold": 0.5, "duplicate_iou": 0.4}})
    with pytest.raises(ValidationError):
        Config.model_validate({"tracker": {"max_age": -1}})
    with pytest.raises(ValidationError):
        Config.model_validate({"tracker": {"iou_threshold": 0.0}})


def test_eval_config_validation() -> None:
    default = Config()
    assert default.eval.n_boot == 2000
    assert default.eval.budget_per == 100
    with pytest.raises(ValidationError, match="budgets"):
        Config.model_validate({"eval": {"budgets": []}})
    with pytest.raises(ValidationError, match="budgets"):
        Config.model_validate({"eval": {"budgets": [1.0, 1.0]}})
    with pytest.raises(ValidationError, match="budgets"):
        Config.model_validate({"eval": {"budgets": [0.0]}})
    with pytest.raises(ValidationError, match="thresholds"):
        Config.model_validate({"eval": {"thresholds": [1.5]}})
    with pytest.raises(ValidationError):
        Config.model_validate({"eval": {"budget_per": 0}})
    with pytest.raises(ValidationError):
        Config.model_validate({"eval": {"n_boot": 0}})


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


def test_provider_fields_parse_from_yaml() -> None:
    cfg = Config.model_validate(
        {
            "verify": {
                "providers": [
                    {
                        "name": "claude",
                        "model_env": "SENTINEL_CLAUDE_MODEL",
                        "api_key_env": "ANTHROPIC_API_KEY",
                        "timeout_s": 12.5,
                        "rpm": 5,
                        "thinking": "minimal",
                    }
                ],
                "hedge": True,
                "crop": {"max_side_px": 384},
            }
        }
    )
    provider = cfg.verify.providers[0]
    assert provider.name == "claude"
    assert provider.timeout_s == pytest.approx(12.5)
    assert provider.rpm == 5
    assert provider.thinking == "minimal"
    assert cfg.verify.hedge is True
    assert cfg.verify.crop.max_side_px == 384


def test_provider_needs_model_env() -> None:
    with pytest.raises(ValidationError):
        Config.model_validate(
            {"verify": {"providers": [{"name": "groq", "api_key_env": "GROQ_API_KEY"}]}}
        )


def test_provider_needs_api_key_env_except_ollama() -> None:
    with pytest.raises(ValidationError, match="api_key_env"):
        Config.model_validate({"verify": {"providers": [{"name": "groq", "model_env": "M"}]}})


def test_ollama_needs_keep_alive() -> None:
    with pytest.raises(ValidationError, match="keep_alive"):
        Config.model_validate({"verify": {"providers": [{"name": "ollama", "model_env": "M"}]}})


def test_keep_alive_only_for_ollama() -> None:
    with pytest.raises(ValidationError, match="keep_alive"):
        Config.model_validate(
            {
                "verify": {
                    "providers": [
                        {
                            "name": "groq",
                            "model_env": "M",
                            "api_key_env": "K",
                            "keep_alive": "30m",
                        }
                    ]
                }
            }
        )


def test_duplicate_provider_is_rejected() -> None:
    entry = {"name": "groq", "model_env": "M", "api_key_env": "K"}
    with pytest.raises(ValidationError, match="repeat"):
        Config.model_validate({"verify": {"providers": [entry, entry]}})


def test_retries_limited_to_one_repair_retry() -> None:
    with pytest.raises(ValidationError):
        Config.model_validate({"verify": {"retries": 2}})


def test_breaker_and_crop_validation() -> None:
    with pytest.raises(ValidationError):
        Config.model_validate({"verify": {"breaker": {"failures": 0}}})
    with pytest.raises(ValidationError):
        Config.model_validate({"verify": {"crop": {"max_side_px": 8}}})


def test_verify_enabled_without_providers_is_rejected() -> None:
    with pytest.raises(ValidationError, match="providers"):
        Config.model_validate({"verify": {"enabled": True, "providers": []}})


def test_resolved_model_reads_environment() -> None:
    provider = ProviderConfig(
        name="groq", model_env="SENTINEL_GROQ_MODEL", api_key_env="GROQ_API_KEY"
    )
    assert provider.resolved_model({"SENTINEL_GROQ_MODEL": "model-x"}) == "model-x"
    with pytest.raises(ValueError, match="SENTINEL_GROQ_MODEL"):
        provider.resolved_model({})
    with pytest.raises(ValueError, match="SENTINEL_GROQ_MODEL"):
        provider.resolved_model({"SENTINEL_GROQ_MODEL": "   "})


def test_detector_classes_must_be_known_item_types() -> None:
    with pytest.raises(ValidationError, match="unknown item types"):
        Config.model_validate({"detector": {"classes": ["loose_battery", "typo_class"]}})


def test_detector_prompts_must_match_classes() -> None:
    with pytest.raises(ValidationError, match="prompts"):
        Config.model_validate(
            {"detector": {"classes": ["loose_battery"], "prompts": {"battery": "battery"}}}
        )


def test_detector_prompts_parse() -> None:
    cfg = Config.model_validate(
        {
            "detector": {
                "kind": "yoloworld",
                "classes": ["loose_battery"],
                "prompts": {"loose_battery": "battery"},
            }
        }
    )
    assert cfg.detector.kind == "yoloworld"
    assert cfg.detector.prompts == {"loose_battery": "battery"}
