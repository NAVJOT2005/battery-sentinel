"""Review-queue JSONL for live and replay runs.

The queue lists items that a person should look at: every Tier-1 pick alert,
every final verifier verdict that is not ``clear``, and any inspect-band track
whose final verdict did not arrive in time. Output is deterministic: items are
sorted by frame, track and kind, with no wall-clock fields.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from sentinel.schemas import Alert, InspectEvent, Verdict

REVIEW_SCHEMA_VERSION = 1


def build_review_items(
    alerts: Sequence[Alert], events: Sequence[InspectEvent]
) -> list[dict[str, Any]]:
    """Build deterministic review-queue entries from alerts and inspect events."""
    items: list[dict[str, Any]] = []
    for alert in alerts:
        items.append(
            {
                "review_id": f"tier1_alert:{alert.track_id}",
                "kind": "tier1_alert",
                "priority": "normal",
                "track_id": alert.track_id,
                "frame_id": alert.frame_id,
                "timestamp": alert.timestamp,
                "detector_class": alert.class_name.value,
                "detector_score": alert.score,
                "verdict": None,
                "item_type": None,
                "reason": "tier1_alert",
                "evidence_visible": "",
                "confidence": None,
                "provider_used": "",
                "model": "",
            }
        )
    final_tracks = {event.track_id for event in events if event.status == "final"}
    for event in events:
        if event.status == "final":
            if event.verdict is Verdict.INSPECT:
                kind = "verifier_inspect"
                priority = "high"
            elif event.verdict in (Verdict.BATTERY_VISIBLE, Verdict.LIKELY_CONTAINS):
                kind = "verifier_alert"
                priority = "normal"
            else:
                continue
        else:
            if event.track_id in final_tracks:
                continue
            kind = "verifier_timeout"
            priority = "high"
        items.append(
            {
                "review_id": f"{kind}:{event.track_id}",
                "kind": kind,
                "priority": priority,
                "track_id": event.track_id,
                "frame_id": event.frame_id,
                "timestamp": event.timestamp,
                "detector_class": event.detector_class.value,
                "detector_score": event.detector_score,
                "verdict": event.verdict.value,
                "item_type": event.item_type.value,
                "reason": event.reason,
                "evidence_visible": event.evidence_visible,
                "confidence": event.confidence,
                "provider_used": event.provider_used,
                "model": event.model,
            }
        )
    items.sort(key=lambda item: (item["frame_id"], item["track_id"], item["kind"]))
    return items


def write_review_queue(items: Sequence[dict[str, Any]], path: str | Path) -> Path:
    """Write review-queue entries as JSONL (one object per line, sorted keys)."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(item, sort_keys=True) for item in items]
    target.write_text(("\n".join(lines) + "\n") if lines else "", encoding="utf-8")
    return target


__all__ = ["REVIEW_SCHEMA_VERSION", "build_review_items", "write_review_queue"]
