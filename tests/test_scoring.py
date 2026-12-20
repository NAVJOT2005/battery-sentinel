from __future__ import annotations

import pytest

from sentinel.config import Config
from sentinel.schemas import InspectEvent, ItemType, Verdict
from sentinel.verify.scoring import (
    decisions_from_events,
    resolve_decision,
    summarize_decisions,
)

BAND = {"trigger_low": 0.45, "trigger_high": 0.75}


def test_scoring_uses_final_verdict_and_counts_retraction() -> None:
    decision = resolve_decision(
        detector_score=0.6,
        alert_threshold=0.35,
        verifier_verdict=Verdict.CLEAR,
        verifier_reason="looks like a lighter",
        **BAND,
    )
    assert decision.state == "final"
    assert decision.alert is False
    assert decision.provisional_alert is True
    assert decision.retracted is True
    assert decision.timed_out is False
    summary = summarize_decisions([decision])
    assert summary.provisional_alerts == 1
    assert summary.retractions == 1
    assert summary.timeouts == 0
    assert summary.alerts == 0


def test_scoring_uses_final_verdict_when_it_alerts() -> None:
    decision = resolve_decision(
        detector_score=0.6,
        alert_threshold=0.35,
        verifier_verdict=Verdict.LIKELY_CONTAINS,
        verifier_reason="vape shape",
        **BAND,
    )
    assert decision.state == "final"
    assert decision.alert is True
    assert decision.provisional_alert is True
    assert decision.retracted is False
    summary = summarize_decisions([decision])
    assert summary.alerts == 1
    assert summary.retractions == 0
    assert summary.timeouts == 0


def test_scoring_falls_back_to_provisional_state_when_no_verdict() -> None:
    decision = resolve_decision(
        detector_score=0.6,
        alert_threshold=0.35,
        verifier_verdict=None,
        **BAND,
    )
    assert decision.state == "timeout"
    assert decision.timed_out is True
    assert decision.verdict is Verdict.INSPECT
    # Provisional state: the Tier-1 alert stands.
    assert decision.alert is True
    assert decision.provisional_alert is True
    assert decision.retracted is False
    summary = summarize_decisions([decision])
    assert summary.timeouts == 1
    assert summary.provisional_alerts == 1
    assert summary.alerts == 1


def test_scoring_treats_provider_unavailable_and_inspect_verdict_as_timeout() -> None:
    unavailable = resolve_decision(
        detector_score=0.6,
        alert_threshold=0.35,
        verifier_verdict=Verdict.INSPECT,
        verifier_reason="provider_unavailable",
        **BAND,
    )
    assert unavailable.state == "timeout"
    assert unavailable.timed_out is True
    assert unavailable.alert is True
    # A real inspect verdict is a final verdict: no alert, the alert is retracted.
    inspect = resolve_decision(
        detector_score=0.6,
        alert_threshold=0.35,
        verifier_verdict=Verdict.INSPECT,
        verifier_reason="unclear crop",
        **BAND,
    )
    assert inspect.state == "final"
    assert inspect.timed_out is False
    assert inspect.alert is False
    assert inspect.retracted is True


def test_scoring_outside_inspect_band_uses_detector_only() -> None:
    high = resolve_decision(detector_score=0.9, alert_threshold=0.35, **BAND)
    assert high.state == "detector"
    assert high.in_inspect_band is False
    assert high.alert is True
    low = resolve_decision(detector_score=0.2, alert_threshold=0.35, **BAND)
    assert low.state == "detector"
    assert low.alert is False
    assert low.provisional_alert is False
    with pytest.raises(ValueError, match="trigger_low"):
        resolve_decision(
            detector_score=0.5,
            alert_threshold=0.35,
            trigger_low=0.8,
            trigger_high=0.7,
        )


def _event(score: float, *, status: str, verdict: Verdict, **extra: object) -> InspectEvent:
    return InspectEvent(
        track_id=1,
        frame_id=0,
        timestamp=0.0,
        status=status,  # type: ignore[arg-type]
        verdict=verdict,
        item_type=ItemType.LOOSE_BATTERY,
        detector_score=score,
        **extra,  # type: ignore[arg-type]
    )


def test_scoring_events_scores_final_within_timeout() -> None:
    events = [
        _event(0.6, status="provisional", verdict=Verdict.INSPECT, reason="inspect_band"),
        _event(
            0.6,
            status="final",
            verdict=Verdict.BATTERY_VISIBLE,
            reason="cell visible",
            time_to_verdict_ms=250.0,
        ),
    ]
    decisions = decisions_from_events(events, timeout_s=5.0, alert_threshold=0.35, **BAND)
    assert len(decisions) == 1
    decision = decisions[0]
    assert decision.state == "final"
    assert decision.alert is True
    assert decision.verdict is Verdict.BATTERY_VISIBLE


def test_scoring_events_after_timeout_use_provisional_state() -> None:
    events = [
        _event(0.6, status="provisional", verdict=Verdict.INSPECT, reason="inspect_band"),
        _event(
            0.6,
            status="final",
            verdict=Verdict.CLEAR,
            reason="late clear",
            time_to_verdict_ms=6000.0,
        ),
    ]
    decisions = decisions_from_events(events, timeout_s=5.0, alert_threshold=0.35, **BAND)
    assert len(decisions) == 1
    decision = decisions[0]
    assert decision.state == "timeout"
    assert decision.timed_out is True
    assert decision.alert is True
    assert decision.retracted is False


def test_scoring_events_provisional_only_is_timeout_and_last_final_wins() -> None:
    events = [
        _event(0.6, status="provisional", verdict=Verdict.INSPECT, reason="inspect_band"),
        _event(
            0.6,
            status="final",
            verdict=Verdict.CLEAR,
            reason="first verdict",
            time_to_verdict_ms=100.0,
        ),
        _event(
            0.6,
            status="final",
            verdict=Verdict.LIKELY_CONTAINS,
            reason="better crop",
            time_to_verdict_ms=200.0,
        ),
    ]
    decisions = decisions_from_events(events, timeout_s=5.0, alert_threshold=0.35, **BAND)
    assert decisions[0].state == "final"
    assert decisions[0].verdict is Verdict.LIKELY_CONTAINS
    assert decisions[0].alert is True
    only_provisional = decisions_from_events(
        events[:1], timeout_s=5.0, alert_threshold=0.35, **BAND
    )
    assert only_provisional[0].state == "timeout"
    with pytest.raises(ValueError, match="timeout_s"):
        decisions_from_events(events, timeout_s=0.0, alert_threshold=0.35, **BAND)


def test_verdict_timeout_is_configurable_with_default_5s() -> None:
    cfg = Config.load("configs/default.yaml")
    assert cfg.verify.verdict_timeout_s == 5.0
    custom = Config.model_validate({"verify": {"verdict_timeout_s": 2.5}})
    assert custom.verify.verdict_timeout_s == 2.5
