from __future__ import annotations

import pytest
from pydantic import ValidationError

from sentinel.schemas import (
    BBox,
    Detection,
    ItemType,
    Track,
    Verdict,
    VerdictRecord,
    VerifierOutput,
)


def test_verdict_set_is_exactly_four() -> None:
    assert [v.value for v in Verdict] == [
        "battery_visible",
        "likely_contains",
        "inspect",
        "clear",
    ]


def test_verifier_output_roundtrip() -> None:
    out = VerifierOutput(
        verdict="likely_contains",
        item_type="battery_device",
        evidence_visible="silver cell visible behind a clear plastic window",
        confidence=0.72,
        reason="cell visible through the window",
    )
    assert out.verdict is Verdict.LIKELY_CONTAINS
    assert VerifierOutput.model_validate_json(out.model_dump_json()) == out


def test_verifier_confidence_out_of_range() -> None:
    with pytest.raises(ValidationError):
        VerifierOutput(
            verdict="clear",
            item_type="lookalike",
            evidence_visible="",
            confidence=1.4,
            reason="no cell visible",
        )


def test_bbox_rejects_inverted_box() -> None:
    with pytest.raises(ValidationError):
        BBox(x1=10, y1=10, x2=5, y2=40)


def test_bbox_size() -> None:
    box = BBox(x1=0, y1=0, x2=30, y2=40)
    assert (box.width, box.height) == (30, 40)


def test_detection_needs_known_class() -> None:
    with pytest.raises(ValidationError):
        Detection(
            class_name="not_a_class",
            score=0.5,
            bbox=BBox(x1=0, y1=0, x2=10, y2=10),
            frame_id=0,
        )


def test_track_last_frame_before_first_is_rejected() -> None:
    with pytest.raises(ValidationError, match="last_frame"):
        Track(
            track_id=1,
            class_name=ItemType.LOOSE_BATTERY,
            best_score=0.9,
            bbox=BBox(x1=0, y1=0, x2=10, y2=10),
            first_frame=10,
            last_frame=3,
            frames_seen=2,
        )


def test_verdict_record_fields_match_brief() -> None:
    record = VerdictRecord(
        track_id=7,
        timestamp=1765400000.0,
        verdict=Verdict.INSPECT,
        item_type=ItemType.UNKNOWN,
        evidence_visible="",
        confidence=0.4,
        detector_score=0.55,
        provider_used="gemini",
        latency_ms=820.0,
        cache_hit=False,
        crop_path="data/crops/t7.png",
    )
    assert record.model_dump().keys() == {
        "track_id",
        "timestamp",
        "verdict",
        "item_type",
        "evidence_visible",
        "confidence",
        "detector_score",
        "provider_used",
        "latency_ms",
        "cache_hit",
        "crop_path",
    }
