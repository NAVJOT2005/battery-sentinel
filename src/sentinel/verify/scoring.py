"""Scoring rule for Tier-2 verdicts at item level.

An item whose detector score falls in the inspect band
(``trigger_low <= score < trigger_high``) gets a provisional Tier-1 alert at
detection when the score is above the scoring threshold. The item-level eval
scores the FINAL verifier verdict when it arrives within the configurable
timeout (``verify.verdict_timeout_s``). If no usable verdict arrives in time,
the eval scores the provisional state: the alert stands. A missing verdict, a
provider failure and ``provider_unavailable`` all count as a timeout.

Items outside the inspect band are scored from the detector alone. The
provisional state is the Tier-1 alert. The counts of provisional alerts,
retractions and timeouts are reported separately from the scored outcome.
"""

from __future__ import annotations

from collections.abc import Collection, Sequence
from dataclasses import dataclass, field

from sentinel.schemas import InspectEvent, Verdict

ALERT_VERDICTS: tuple[Verdict, ...] = (Verdict.BATTERY_VISIBLE, Verdict.LIKELY_CONTAINS)
PROVIDER_UNAVAILABLE = "provider_unavailable"
DEFAULT_VERDICT_TIMEOUT_S = 5.0


@dataclass(frozen=True)
class VerifierDecision:
    """One item-level decision for the scoring rule."""

    track_id: int
    detector_score: float
    in_inspect_band: bool
    state: str  # "detector" | "final" | "timeout"
    verdict: Verdict | None
    alert: bool
    provisional_alert: bool
    retracted: bool
    timed_out: bool
    reason: str = ""


@dataclass(frozen=True)
class DecisionSummary:
    """Separate counts for provisional alerts, retractions and timeouts."""

    n: int
    alerts: int
    provisional_alerts: int
    retractions: int
    timeouts: int
    final_decisions: int
    detector_decisions: int
    by_state: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, int | dict[str, int]]:
        return {
            "n": self.n,
            "alerts": self.alerts,
            "provisional_alerts": self.provisional_alerts,
            "retractions": self.retractions,
            "timeouts": self.timeouts,
            "final_decisions": self.final_decisions,
            "detector_decisions": self.detector_decisions,
            "by_state": dict(self.by_state),
        }


def resolve_decision(
    *,
    detector_score: float,
    alert_threshold: float,
    trigger_low: float,
    trigger_high: float,
    verifier_verdict: Verdict | None = None,
    verifier_reason: str = "",
    alert_verdicts: Collection[Verdict] = ALERT_VERDICTS,
) -> VerifierDecision:
    """Resolve one item to a scored alert decision.

    A detector score strictly above ``alert_threshold`` is a Tier-1 alert
    (same strict convention as the evaluation metrics).
    """
    if not 0.0 <= trigger_low < trigger_high <= 1.0:
        raise ValueError("trigger_low and trigger_high must satisfy 0 <= low < high <= 1")
    provisional_alert = detector_score > alert_threshold
    in_band = trigger_low <= detector_score < trigger_high
    if not in_band:
        return VerifierDecision(
            track_id=0,
            detector_score=detector_score,
            in_inspect_band=False,
            state="detector",
            verdict=None,
            alert=provisional_alert,
            provisional_alert=provisional_alert,
            retracted=False,
            timed_out=False,
        )
    if verifier_verdict is None or verifier_reason == PROVIDER_UNAVAILABLE:
        return VerifierDecision(
            track_id=0,
            detector_score=detector_score,
            in_inspect_band=True,
            state="timeout",
            verdict=Verdict.INSPECT,
            alert=provisional_alert,
            provisional_alert=provisional_alert,
            retracted=False,
            timed_out=True,
            reason=verifier_reason or "no_verdict_within_timeout",
        )
    alert = verifier_verdict in alert_verdicts
    return VerifierDecision(
        track_id=0,
        detector_score=detector_score,
        in_inspect_band=True,
        state="final",
        verdict=verifier_verdict,
        alert=alert,
        provisional_alert=provisional_alert,
        retracted=provisional_alert and not alert,
        timed_out=False,
        reason=verifier_reason,
    )


def decisions_from_events(
    events: Sequence[InspectEvent],
    *,
    timeout_s: float,
    alert_threshold: float,
    trigger_low: float,
    trigger_high: float,
    alert_verdicts: Collection[Verdict] = ALERT_VERDICTS,
) -> list[VerifierDecision]:
    """Apply the scoring rule to a stream of provisional and final events.

    Events are grouped by track id in first-seen order. The last final event
    is the scored verdict when its ``time_to_verdict_ms`` is within
    ``timeout_s``. Otherwise the provisional state is scored.
    """
    if timeout_s <= 0:
        raise ValueError("timeout_s must be greater than 0")
    order: list[int] = []
    provisional: dict[int, InspectEvent] = {}
    finals: dict[int, InspectEvent] = {}
    for event in events:
        if event.track_id not in order:
            order.append(event.track_id)
        if event.status == "provisional":
            provisional.setdefault(event.track_id, event)
        else:
            finals[event.track_id] = event
    decisions: list[VerifierDecision] = []
    timeout_ms = timeout_s * 1000.0
    for track_id in order:
        first = provisional.get(track_id)
        last_final = finals.get(track_id)
        base = last_final if last_final is not None else first
        if base is None:
            continue
        score = float(base.detector_score)
        if first is not None:
            score = max(score, float(first.detector_score))
        if last_final is not None and last_final.time_to_verdict_ms <= timeout_ms:
            verdict = last_final.verdict
            reason = last_final.reason
            usable = reason != PROVIDER_UNAVAILABLE
        else:
            verdict = None
            reason = ""
            usable = False
        decision = resolve_decision(
            detector_score=score,
            alert_threshold=alert_threshold,
            trigger_low=trigger_low,
            trigger_high=trigger_high,
            verifier_verdict=verdict if usable else None,
            verifier_reason=reason if usable else "no_verdict_within_timeout",
            alert_verdicts=alert_verdicts,
        )
        decisions.append(
            VerifierDecision(
                track_id=track_id,
                detector_score=decision.detector_score,
                in_inspect_band=decision.in_inspect_band,
                state=decision.state,
                verdict=decision.verdict,
                alert=decision.alert,
                provisional_alert=decision.provisional_alert,
                retracted=decision.retracted,
                timed_out=decision.timed_out,
                reason=decision.reason,
            )
        )
    return decisions


def summarize_decisions(decisions: Sequence[VerifierDecision]) -> DecisionSummary:
    """Count alerts, provisional alerts, retractions and timeouts separately."""
    by_state: dict[str, int] = {}
    for decision in decisions:
        by_state[decision.state] = by_state.get(decision.state, 0) + 1
    return DecisionSummary(
        n=len(decisions),
        alerts=sum(1 for decision in decisions if decision.alert),
        provisional_alerts=sum(1 for decision in decisions if decision.provisional_alert),
        retractions=sum(1 for decision in decisions if decision.retracted),
        timeouts=sum(1 for decision in decisions if decision.timed_out),
        final_decisions=sum(1 for decision in decisions if decision.state == "final"),
        detector_decisions=sum(1 for decision in decisions if decision.state == "detector"),
        by_state=by_state,
    )


__all__ = [
    "ALERT_VERDICTS",
    "DEFAULT_VERDICT_TIMEOUT_S",
    "PROVIDER_UNAVAILABLE",
    "DecisionSummary",
    "VerifierDecision",
    "decisions_from_events",
    "resolve_decision",
    "summarize_decisions",
]
