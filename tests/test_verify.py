from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from sentinel.config import BreakerConfig, Config
from sentinel.detect.base import Detector
from sentinel.envcheck import load_env_file
from sentinel.live import Tier1Engine
from sentinel.schemas import BBox, Detection, ItemType, Verdict, VerifierOutput
from sentinel.sources.base import Frame
from sentinel.track import IouTracker
from sentinel.verify import (
    CircuitBreaker,
    FixtureClient,
    FixtureEntry,
    PromptRequest,
    PromptTemplate,
    ProviderClient,
    ProviderError,
    ProviderHttpError,
    ProviderRateLimited,
    ProviderTimeout,
    Router,
    SchemaError,
    TokenBucket,
    VerifyOutcome,
    VerifyQueue,
    VerifyTask,
    apply_guardrails,
    build_provider_clients,
    cache_key,
    crop_from_image,
    extract_crop,
    load_fixtures,
    parse_verifier_output,
    write_fixtures,
)
from sentinel.verify.bench import BenchCrop, run_bench, select_bench_crops
from sentinel.verify.cache import CacheStore
from sentinel.verify.queue import PRIORITY_HIGH, PRIORITY_LOW
from sentinel.verify.router import REPAIR_NOTE

VALID_REPLY = json.dumps(
    {
        "verdict": "battery_visible",
        "item_type": "loose_battery",
        "evidence_visible": "metal cell with label visible",
        "confidence": 0.9,
        "reason": "cell label",
    }
)
CLEAR_REPLY = json.dumps(
    {
        "verdict": "clear",
        "item_type": "lookalike",
        "evidence_visible": "plastic bottle only",
        "confidence": 0.8,
        "reason": "not a battery",
    }
)


class FakeProvider(ProviderClient):
    def __init__(
        self,
        name: str = "groq",
        model: str = "fake-model",
        replies: list[object] | None = None,
        errors: list[Exception | None] | None = None,
        *,
        delay: float = 0.0,
        rpm: int = 600,
        timeout_s: float = 1.0,
    ) -> None:
        self.name = name
        self.model = model
        self.timeout_s = timeout_s
        self.rpm = rpm
        self.replies = list(replies if replies is not None else [VALID_REPLY])
        self.errors = list(errors or [])
        self.delay = delay
        self.calls: list[PromptRequest] = []
        self._lock = threading.Lock()

    def complete(self, request: PromptRequest) -> str:
        with self._lock:
            self.calls.append(request)
        if self.delay:
            time.sleep(self.delay)
        if self.errors:
            error = self.errors.pop(0) if len(self.errors) > 1 else self.errors[0]
            if error is not None:
                raise error
        reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        if callable(reply):
            return str(reply(request))
        return str(reply)


class FakeClock:
    def __init__(self, start: float = 100.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def _crop(width: int = 64, height: int = 48, color: int = 120):  # type: ignore[no-untyped-def]
    image = np.full((height, width, 3), color, dtype=np.uint8)
    return extract_crop(image, BBox(x1=0, y1=0, x2=40, y2=30), max_side_px=64)


def _router(
    clients: list[ProviderClient],
    *,
    prompt: PromptTemplate | None = None,
    cache: CacheStore | None = None,
    retries: int = 1,
    trigger_high: float = 0.75,
    breaker: BreakerConfig | None = None,
    clock=None,
) -> Router:
    return Router(
        clients,
        prompt=prompt or PromptTemplate.from_text("test prompt", version="test"),
        cache=cache,
        breaker=breaker or BreakerConfig(failures=3, cooldown_s=30.0),
        retries=retries,
        trigger_high=trigger_high,
        clock=clock or time.monotonic,
    )


# --- prompt, crop and parse -------------------------------------------------


def test_prompt_loads_versioned_file_and_hash_changes_with_text() -> None:
    prompt = PromptTemplate.load()
    assert prompt.version == "verify_v1"
    assert len(prompt.sha256) == 64
    assert "battery_visible" in prompt.text
    assert "inspect" in prompt.text
    assert "evidence_visible" in prompt.text
    changed = PromptTemplate.from_text(prompt.text + "\nExtra rule.", version="verify_v1")
    assert changed.sha256 != prompt.sha256
    with pytest.raises(FileNotFoundError):
        PromptTemplate.load("does_not_exist")


def test_crop_extracts_clamps_and_limits_side() -> None:
    image = np.zeros((100, 200, 3), dtype=np.uint8)
    image[10:60, 20:80] = 200
    crop = extract_crop(image, BBox(x1=20, y1=10, x2=1000, y2=1000), max_side_px=32)
    assert max(crop.width, crop.height) <= 32
    assert crop.crop_hash == crop.crop_hash
    again = extract_crop(image, BBox(x1=20, y1=10, x2=1000, y2=1000), max_side_px=32)
    assert again.crop_hash == crop.crop_hash
    with pytest.raises(ValueError):
        extract_crop(np.zeros((10, 10, 3), dtype=np.uint8), BBox(x1=50, y1=50, x2=60, y2=60))
    with pytest.raises(ValueError):
        extract_crop(np.zeros((10, 10), dtype=np.uint8), BBox(x1=0, y1=0, x2=5, y2=5))


def test_crop_hash_is_stable_for_same_pixels() -> None:
    # Hash covers pixels and size, not PNG bytes, so it is the same on every OS.
    image = np.full((48, 64, 3), 100, dtype=np.uint8)
    crop = extract_crop(image, BBox(x1=0, y1=0, x2=40, y2=30), max_side_px=64)
    assert crop.crop_hash == "560d5fdaa94609219e541b316449c1e073d545c2a510a01e160a1f889f7d369b"
    other = np.full((48, 64, 3), 101, dtype=np.uint8)
    changed = extract_crop(other, BBox(x1=0, y1=0, x2=40, y2=30), max_side_px=64)
    assert changed.crop_hash != crop.crop_hash


def test_crop_from_image_limits_whole_photo() -> None:
    image = np.zeros((600, 800, 3), dtype=np.uint8)
    crop = crop_from_image(image, max_side_px=128)
    assert max(crop.width, crop.height) == 128


def test_parse_accepts_valid_json_and_rejects_bad_replies() -> None:
    parsed = parse_verifier_output(VALID_REPLY)
    assert parsed.verdict is Verdict.BATTERY_VISIBLE
    assert parsed.item_type is ItemType.LOOSE_BATTERY
    fenced = "```json\n" + VALID_REPLY + "\n```"
    assert parse_verifier_output(fenced).verdict is Verdict.BATTERY_VISIBLE
    for bad in [
        "",
        "no json here",
        "{not valid json}",
        '{"verdict": "maybe", "item_type": "unknown", "evidence_visible": "", '
        '"confidence": 0.5, "reason": "x"}',
        '{"verdict": "clear"}',
    ]:
        with pytest.raises(SchemaError):
            parse_verifier_output(bad)


def test_guardrails_downgrade_battery_visible_without_evidence() -> None:
    output = VerifierOutput(
        verdict=Verdict.BATTERY_VISIBLE,
        item_type=ItemType.LOOSE_BATTERY,
        evidence_visible="   ",
        confidence=0.9,
        reason="guess",
    )
    final, note = apply_guardrails(output, 0.5, 0.75)
    assert final.verdict is Verdict.INSPECT
    assert final.reason == "empty_evidence"
    assert note == "battery_visible_empty_evidence"


def test_guardrails_downgrade_clear_that_contradicts_high_detector_score() -> None:
    output = VerifierOutput(
        verdict=Verdict.CLEAR,
        item_type=ItemType.LOOKALIKE,
        evidence_visible="plastic bottle",
        confidence=0.9,
        reason="not a battery",
    )
    high, note = apply_guardrails(output, 0.8, 0.75)
    assert high.verdict is Verdict.INSPECT
    assert high.reason == "contradicts_high_detector"
    assert note == "clear_contradicts_high_detector"
    low, low_note = apply_guardrails(output, 0.3, 0.75)
    assert low.verdict is Verdict.CLEAR
    assert low_note is None


# --- router -----------------------------------------------------------------


def test_timeout_fails_over_once_without_same_provider_retry() -> None:
    slow = FakeProvider("groq", "m1", errors=[ProviderTimeout("groq: timeout")])
    fast = FakeProvider("gemini", "m2", replies=[VALID_REPLY])
    router = _router([slow, fast])
    outcome = router.verify(_crop(), detector_score=0.5)
    assert outcome.provider_used == "gemini"
    assert outcome.verdict is Verdict.BATTERY_VISIBLE
    assert len(slow.calls) == 1
    assert len(fast.calls) == 1
    statuses = [entry["status"] for entry in outcome.attempts]
    assert statuses == ["timeout", "ok"]


def test_429_skips_provider_and_fails_over() -> None:
    limited = FakeProvider("groq", "m1", errors=[ProviderRateLimited("groq: HTTP 429")])
    fast = FakeProvider("gemini", "m2", replies=[VALID_REPLY])
    router = _router([limited, fast])
    outcome = router.verify(_crop(), detector_score=0.5)
    assert outcome.provider_used == "gemini"
    assert len(limited.calls) == 1
    assert [entry["status"] for entry in outcome.attempts] == ["rate_limited", "ok"]


def test_invalid_json_gets_one_repair_retry_on_same_provider() -> None:
    client = FakeProvider("groq", "m1", replies=["not json", VALID_REPLY])
    router = _router([client])
    outcome = router.verify(_crop(), detector_score=0.5)
    assert outcome.provider_used == "groq"
    assert outcome.verdict is Verdict.BATTERY_VISIBLE
    assert len(client.calls) == 2
    assert client.calls[0].repair_note is None
    assert client.calls[1].repair_note == REPAIR_NOTE
    assert [entry["status"] for entry in outcome.attempts] == ["schema_invalid", "ok"]
    assert outcome.attempts[-1]["repair_used"] is True


def test_invalid_json_twice_fails_over_after_one_retry() -> None:
    bad = FakeProvider("groq", "m1", replies=["not json"])
    good = FakeProvider("gemini", "m2", replies=[CLEAR_REPLY])
    router = _router([bad, good])
    outcome = router.verify(_crop(), detector_score=0.2)
    assert outcome.provider_used == "gemini"
    assert len(bad.calls) == 2
    assert outcome.verdict is Verdict.CLEAR


def test_all_providers_fail_returns_inspect_provider_unavailable() -> None:
    one = FakeProvider("groq", "m1", errors=[ProviderTimeout("timeout")])
    two = FakeProvider("gemini", "m2", errors=[ProviderError("http 500")])
    router = _router([one, two])
    outcome = router.verify(_crop(), detector_score=0.5)
    assert outcome.verdict is Verdict.INSPECT
    assert outcome.reason == "provider_unavailable"
    assert outcome.provider_used == "none"
    assert outcome.item_type is ItemType.UNKNOWN


def test_empty_provider_list_returns_inspect() -> None:
    outcome = _router([]).verify(_crop(), detector_score=0.5)
    assert outcome.verdict is Verdict.INSPECT
    assert outcome.reason == "provider_unavailable"


def test_breaker_opens_recovers_and_skips_provider() -> None:
    clock = FakeClock()
    client = FakeProvider("groq", "m1", errors=[ProviderError("down")])
    router = _router(
        [client],
        breaker=BreakerConfig(failures=2, cooldown_s=10.0),
        clock=clock,
    )
    crop = _crop()
    assert router.verify(crop, detector_score=0.5).reason == "provider_unavailable"
    assert len(client.calls) == 1
    # Second failure opens the breaker.
    assert router.verify(crop, detector_score=0.5).reason == "provider_unavailable"
    assert len(client.calls) == 2
    # During cooldown the provider is skipped.
    outcome = router.verify(crop, detector_score=0.5)
    assert len(client.calls) == 2
    assert outcome.attempts[0]["status"] == "breaker_open"
    # After cooldown one probe is allowed and succeeds.
    clock.advance(11.0)
    client.errors = []
    client.replies = [VALID_REPLY]
    outcome = router.verify(crop, detector_score=0.5)
    assert outcome.verdict is Verdict.BATTERY_VISIBLE
    assert len(client.calls) == 3
    # Breaker is closed again.
    assert router.verify(crop, detector_score=0.5).verdict is Verdict.BATTERY_VISIBLE
    assert len(client.calls) == 4


def test_breaker_reopens_when_probe_fails() -> None:
    clock = FakeClock()
    breaker = CircuitBreaker(failures=1, cooldown_s=5.0, clock=clock)
    assert breaker.allow()
    breaker.record_failure()
    assert not breaker.allow()
    clock.advance(6.0)
    assert breaker.allow()  # single probe
    assert not breaker.allow()  # probe already in flight
    breaker.record_failure()
    assert not breaker.allow()
    clock.advance(6.0)
    assert breaker.allow()
    breaker.record_success()
    assert breaker.allow()
    assert breaker.allow()


def test_token_bucket_limits_to_rpm() -> None:
    clock = FakeClock()
    bucket = TokenBucket(rpm=2, clock=clock)
    assert bucket.try_take()
    assert bucket.try_take()
    assert not bucket.try_take()
    assert bucket.wait_time_s() == pytest.approx(30.0)
    clock.advance(30.0)
    assert bucket.try_take()


def test_local_rate_limit_fails_over_without_call() -> None:
    clock = FakeClock()
    limited = FakeProvider("groq", "m1", rpm=1)
    fast = FakeProvider("gemini", "m2", replies=[VALID_REPLY])
    router = _router([limited, fast], clock=clock)
    first = router.verify(_crop(color=10), detector_score=0.5)
    assert first.provider_used == "groq"
    second = router.verify(_crop(color=20), detector_score=0.5)
    assert second.provider_used == "gemini"
    assert len(limited.calls) == 1


# --- cache ------------------------------------------------------------------


def test_cache_hit_makes_no_provider_call_and_prompt_change_invalidates(
    tmp_path: Path,
) -> None:
    cache = CacheStore(tmp_path / "cache")
    client = FakeProvider("groq", "m1", replies=[VALID_REPLY])
    prompt = PromptTemplate.from_text("prompt one", version="test")
    router = _router([client], prompt=prompt, cache=cache)
    crop = _crop()

    first = router.verify(crop, detector_score=0.5)
    assert first.cache_hit is False
    assert len(client.calls) == 1

    second = router.verify(crop, detector_score=0.5)
    assert second.cache_hit is True
    assert second.verdict is Verdict.BATTERY_VISIBLE
    assert second.provider_used == "groq"
    assert len(client.calls) == 1

    # Same crop, changed prompt: new key, so the provider is called again.
    changed_prompt = PromptTemplate.from_text("prompt two", version="test")
    changed_router = _router([client], prompt=changed_prompt, cache=cache)
    third = changed_router.verify(crop, detector_score=0.5)
    assert third.cache_hit is False
    assert len(client.calls) == 2

    # New model or provider name: new key too.
    other_model = FakeProvider("groq", "m2", replies=[VALID_REPLY])
    model_router = _router([other_model], prompt=prompt, cache=cache)
    assert model_router.verify(crop, detector_score=0.5).cache_hit is False
    assert len(other_model.calls) == 1
    assert cache_key(crop.crop_hash, prompt.sha256, "groq", "m1") != cache_key(
        crop.crop_hash, prompt.sha256, "groq", "m2"
    )
    # Guardrails still run on cache hits: high score clear becomes inspect.
    clear_cache = CacheStore(tmp_path / "cache2")
    clear_client = FakeProvider("groq", "m1", replies=[CLEAR_REPLY])
    clear_router = _router([clear_client], prompt=prompt, cache=clear_cache)
    assert clear_router.verify(crop, detector_score=0.9).verdict is Verdict.INSPECT
    cached = clear_router.verify(crop, detector_score=0.9)
    assert cached.cache_hit is True
    assert cached.verdict is Verdict.INSPECT
    assert cached.reason == "contradicts_high_detector"


def test_time_to_verdict_is_measured_from_detection() -> None:
    clock = FakeClock(start=50.0)

    class SteppingProvider(FakeProvider):
        def complete(self, request: PromptRequest) -> str:
            clock.advance(0.25)
            return super().complete(request)

    client = SteppingProvider("groq", "m1", replies=[VALID_REPLY])
    router = _router([client], clock=clock)
    outcome = router.verify(_crop(), detector_score=0.5, detected_monotonic=49.5)
    assert outcome.latency_ms == pytest.approx(250.0)
    assert outcome.time_to_verdict_ms == pytest.approx(750.0)


# --- queue: drop policy and non-blocking frame loop -------------------------


class BlockingRouter:
    def __init__(self) -> None:
        self.release = threading.Event()
        self.started = threading.Event()
        self.calls: list[dict[str, object]] = []

    def verify(
        self,
        crop,
        *,
        detector_score: float,
        detector_class: ItemType = ItemType.UNKNOWN,
        detected_monotonic: float | None = None,
    ) -> VerifyOutcome:
        self.calls.append({"crop": crop, "score": detector_score})
        self.started.set()
        self.release.wait(timeout=5.0)
        return VerifyOutcome(
            verdict=Verdict.BATTERY_VISIBLE,
            item_type=ItemType.LOOSE_BATTERY,
            evidence_visible="cell",
            confidence=0.9,
            reason="visible cell",
            provider_used="fake",
            model="fake-model",
            latency_ms=1.0,
            time_to_verdict_ms=1.0,
        )


def _task(request_id: int, priority: int, track_id: int | None = None) -> VerifyTask:
    return VerifyTask(
        request_id=request_id,
        track_id=track_id if track_id is not None else request_id,
        frame_id=0,
        timestamp=0.0,
        crop=_crop(),
        detector_score=0.5,
        detector_class=ItemType.LOOSE_BATTERY,
        detected_monotonic=time.monotonic(),
        priority=priority,
    )


def test_queue_full_drops_oldest_low_priority_then_incoming() -> None:
    router = BlockingRouter()
    queue = VerifyQueue(router, max_queue=2)  # type: ignore[arg-type]
    try:
        # First task goes in flight (worker blocked on the router).
        assert queue.submit(_task(0, PRIORITY_LOW, track_id=100)) == "queued"
        assert router.started.wait(timeout=2.0)
        # Queue now holds two low-priority tasks.
        assert queue.submit(_task(1, PRIORITY_LOW, track_id=101)) == "queued"
        assert queue.submit(_task(2, PRIORITY_LOW, track_id=102)) == "queued"
        # Full: drop oldest low-priority (task 1) and queue the high-priority task.
        assert queue.submit(_task(3, PRIORITY_HIGH, track_id=103)) == "queued_dropped_oldest_low"
        dropped = queue.dropped()
        assert len(dropped) == 1
        assert dropped[0]["reason"] == "queue_full_dropped_oldest_low"
        assert dropped[0]["request_id"] == 1
        # Drop the remaining low-priority task (task 2).
        assert queue.submit(_task(4, PRIORITY_HIGH, track_id=104)) == "queued_dropped_oldest_low"
        assert queue.dropped()[-1]["request_id"] == 2
        # Queue is all high priority: drop the incoming task.
        assert queue.submit(_task(5, PRIORITY_HIGH, track_id=105)) == "dropped_incoming"
        dropped = queue.dropped()
        assert dropped[-1]["reason"] == "queue_full_dropped_incoming"
        assert dropped[-1]["request_id"] == 5
        # Release the worker and collect all results.
        router.release.set()
        assert queue.wait_idle(timeout=5.0)
        results = queue.poll()
        assert sorted(result.request_id for result in results) == [0, 3, 4]
        assert {result.track_id for result in results} == {100, 103, 104}
    finally:
        router.release.set()
        queue.close()


class _ScriptedDetector(Detector):
    classes = ("loose_battery", "battery_device", "lookalike")

    def __init__(
        self, items: dict[int, list[tuple[ItemType, float, tuple[float, float, float, float]]]]
    ):
        self.items = items

    def predict(self, image: np.ndarray, frame_id: int = 0) -> list[Detection]:
        return [
            Detection(
                class_name=cls,
                score=score,
                bbox=BBox(x1=box[0], y1=box[1], x2=box[2], y2=box[3]),
                frame_id=frame_id,
            )
            for cls, score, box in self.items.get(frame_id, [])
        ]


def _frame(frame_id: int, width: int = 64, height: int = 48) -> Frame:
    image = np.full((height, width, 3), 100, dtype=np.uint8)
    return Frame(frame_id=frame_id, timestamp=float(frame_id), session="s1", image=image, path=None)


def test_slow_provider_does_not_slow_frame_loop_and_tier1_alerts_are_immediate() -> None:
    # Fake client blocks until released; Tier-1 alert and inspect are immediate.
    release = threading.Event()

    class SlowProvider(FakeProvider):
        def complete(self, request: PromptRequest) -> str:
            self.calls.append(request)
            release.wait(timeout=5.0)
            return VALID_REPLY

    slow = SlowProvider("groq", "m1")
    router = _router([slow])
    queue = VerifyQueue(router, max_queue=4)
    box = (4.0, 4.0, 24.0, 20.0)
    detector = _ScriptedDetector(
        {
            index: [
                (ItemType.LOOSE_BATTERY, 0.95, (30.0, 4.0, 50.0, 20.0)),  # Tier-1 alert
                (ItemType.LOOSE_BATTERY, 0.55, box),  # inspect band
            ]
            for index in range(3)
        }
    )
    engine = Tier1Engine(
        detector,
        alert_threshold=0.6,
        tracker=IouTracker(max_age=5),
        verify_queue=queue,
        trigger_low=0.45,
        trigger_high=0.75,
    )
    started = time.perf_counter()
    result = engine.process(_frame(0))
    elapsed = time.perf_counter() - started
    assert elapsed < 0.2
    # Tier-1 alert for the high-score track is raised at once.
    assert len(result.alerts) == 1
    assert result.alerts[0].score == pytest.approx(0.95)
    # Inspect-band track gets a provisional inspect immediately.
    provisional = [event for event in result.events if event.status == "provisional"]
    assert len(provisional) == 1
    assert provisional[0].verdict is Verdict.INSPECT
    assert provisional[0].track_id == 1
    assert provisional[0].time_to_verdict_ms == 0.0
    # More frames return at once and do not submit the same track again.
    started = time.perf_counter()
    for frame_id in (1, 2):
        result = engine.process(_frame(frame_id))
        assert result.events == ()
    assert time.perf_counter() - started < 0.2
    # Release the slow provider; the final verdict arrives with time-to-verdict.
    release.set()
    finals = engine.drain_verify(timeout=5.0)
    assert len(finals) == 1
    assert finals[0].status == "final"
    assert finals[0].verdict is Verdict.BATTERY_VISIBLE
    assert finals[0].provider_used == "groq"
    # Wall-clock resolution on Windows is tick-based, so only check it is set.
    assert finals[0].time_to_verdict_ms >= 0.0
    assert len(slow.calls) == 1
    # One provisional and one final event logged per track.
    assert [event.status for event in engine.verify_events] == ["provisional", "final"]
    queue.close()


def test_engine_reverifies_only_on_materially_better_crop() -> None:
    client = FakeProvider("groq", "m1", replies=[VALID_REPLY])
    router = _router([client])
    queue = VerifyQueue(router, max_queue=4)
    box = (4.0, 4.0, 24.0, 20.0)
    detector = _ScriptedDetector(
        {
            0: [(ItemType.LOOSE_BATTERY, 0.50, box)],
            1: [(ItemType.LOOSE_BATTERY, 0.54, box)],  # small gain: no re-verify
            # +0.18 and a slightly different box (different crop): re-verify
            2: [(ItemType.LOOSE_BATTERY, 0.68, (5.0, 4.0, 26.0, 21.0))],
        }
    )
    engine = Tier1Engine(
        detector,
        alert_threshold=0.95,
        tracker=IouTracker(max_age=5),
        verify_queue=queue,
        trigger_low=0.45,
        trigger_high=0.75,
    )
    engine.process(_frame(0))
    engine.process(_frame(1))
    engine.process(_frame(2))
    engine.drain_verify(timeout=5.0)
    assert len(client.calls) == 2
    queue.close()


def test_engine_queue_full_logs_drop_without_blocking(caplog) -> None:  # type: ignore[no-untyped-def]
    release = threading.Event()

    class SlowProvider(FakeProvider):
        def complete(self, request: PromptRequest) -> str:
            self.calls.append(request)
            release.wait(timeout=5.0)
            return VALID_REPLY

    client = SlowProvider("groq", "m1")
    router = _router([client])
    queue = VerifyQueue(router, max_queue=1)
    # Three separate tracks in the inspect band arrive over three frames.
    detector = _ScriptedDetector(
        {
            0: [(ItemType.LOOSE_BATTERY, 0.50, (2.0, 2.0, 12.0, 12.0))],
            1: [(ItemType.LOOSE_BATTERY, 0.50, (2.0, 2.0, 12.0, 12.0))],
            5: [(ItemType.LOOSE_BATTERY, 0.52, (40.0, 2.0, 52.0, 12.0))],
            10: [(ItemType.LOOSE_BATTERY, 0.54, (20.0, 25.0, 30.0, 35.0))],
        }
    )
    engine = Tier1Engine(
        detector,
        alert_threshold=0.95,
        tracker=IouTracker(max_age=1),
        verify_queue=queue,
        trigger_low=0.45,
        trigger_high=0.75,
    )
    with caplog.at_level("WARNING", logger="sentinel.verify"):
        for frame_id in range(0, 11):
            engine.process(_frame(frame_id))
    assert any("verifier queue full" in record.message for record in caplog.records)
    assert len(queue.dropped()) >= 1
    release.set()
    engine.drain_verify(timeout=5.0)
    queue.close()


# --- fixtures and bench -----------------------------------------------------


def test_fixture_client_replays_recorded_reply_and_never_calls_live(tmp_path: Path) -> None:
    prompt = PromptTemplate.from_text("fixture prompt", version="test")
    crop = _crop()
    entry = FixtureEntry(
        provider="groq",
        model="fixture-model",
        recorded_at="2026-12-16T00:00:00+00:00",
        prompt_sha256=prompt.sha256,
        crop_hash=crop.crop_hash,
        response=VALID_REPLY,
        schema_valid=True,
        crop_id="crop-1",
    )
    path = write_fixtures([entry], tmp_path / "fixtures.jsonl")
    loaded = load_fixtures(path)
    assert loaded == [entry]
    client = FixtureClient("groq", "fixture-model", loaded)
    router = _router([client], prompt=prompt)
    outcome = router.verify(crop, detector_score=0.5)
    assert outcome.provider_used == "groq"
    assert outcome.model == "fixture-model"
    assert outcome.verdict is Verdict.BATTERY_VISIBLE
    assert len(client.calls) == 1
    # Changed prompt: no fixture match, no live fallback, returns inspect.
    other_prompt = PromptTemplate.from_text("changed prompt", version="test")
    other_router = _router([FixtureClient("groq", "fixture-model", loaded)], prompt=other_prompt)
    missing = other_router.verify(crop, detector_score=0.5)
    assert missing.verdict is Verdict.INSPECT
    assert missing.reason == "provider_unavailable"
    # Fixtures reject missing records fields.
    with pytest.raises(ValidationError):
        FixtureEntry(provider="groq")


def test_committed_replay_fixture_serves_verdict_without_network() -> None:
    prompt = PromptTemplate.load()
    entries = load_fixtures("eval/fixtures/verify/replay_smoke.jsonl")
    assert len(entries) == 1
    entry = entries[0]
    assert entry.provider == "fixture"
    assert entry.model == "fixture-model"
    assert entry.recorded_at == "2026-12-16T00:00:00+00:00"
    assert entry.prompt_sha256 == prompt.sha256
    image = np.full((48, 64, 3), 100, dtype=np.uint8)
    crop = extract_crop(image, BBox(x1=0, y1=0, x2=40, y2=30), max_side_px=64)
    assert crop.crop_hash == entry.crop_hash
    client = FixtureClient("fixture", "fixture-model", entries)
    router = _router([client], prompt=prompt)
    outcome = router.verify(crop, detector_score=0.5)
    assert outcome.provider_used == "fixture"
    assert outcome.model == "fixture-model"
    assert outcome.verdict is Verdict.BATTERY_VISIBLE
    assert outcome.reason == "fixture_smoke"


def test_bench_reports_latency_and_schema_rates_only() -> None:
    prompt = PromptTemplate.from_text("bench prompt", version="test")
    crops = [
        BenchCrop(crop_id="c1", source="public_external", crop=_crop(color=10)),
        BenchCrop(crop_id="c2", source="public_external", crop=_crop(color=200)),
    ]
    ok = FakeProvider("groq", "m-ok", replies=[VALID_REPLY])
    limited = FakeProvider("gemini", "m-rl", errors=[ProviderRateLimited("429")])
    timeouts = FakeProvider("ollama", "m-to", errors=[ProviderTimeout("timeout")])
    repair = FakeProvider(
        "claude", "m-repair", replies=["bad json", VALID_REPLY, "bad", VALID_REPLY]
    )
    auth = FakeProvider("other", "m-auth", errors=[ProviderHttpError("HTTP 401", status_code=401)])
    skipped = [{"name": "nokey", "reason": "api key env NOPE is not set"}]
    report, entries = run_bench(
        [ok, limited, timeouts, repair, auth],
        skipped,
        crops,
        prompt,
        retries=1,
        recorded_at="2026-12-16T00:00:00+00:00",
        sleep=lambda _seconds: None,
        min_calls=1,
    )
    assert report["recorded_at"] == "2026-12-16T00:00:00+00:00"
    assert report["prompt_sha256"] == prompt.sha256
    assert "No accuracy numbers" in report["note"]
    for row in report["providers"]:
        assert all("accuracy" not in key for key in row)
    rows = {row["name"]: row for row in report["providers"]}
    assert rows["nokey"]["status"] == "not_configured"
    assert rows["nokey"]["routable"] is False
    ok_row = rows["groq"]
    assert ok_row["status"] == "ok"
    assert ok_row["routable"] is True
    assert ok_row["n_responses"] == 2
    assert ok_row["schema_valid_rate"] == pytest.approx(1.0)
    assert ok_row["error_rate"] == pytest.approx(0.0)
    assert ok_row["rate_limited_429_rate"] == pytest.approx(0.0)
    assert ok_row["latency_ms_p50"] is not None
    assert ok_row["latency_ms_p95"] is not None
    assert ok_row["time_to_verdict_ms_p50"] is not None
    assert ok_row["time_to_verdict_ms_p95"] is not None
    rl_row = rows["gemini"]
    assert rl_row["status"] == "rate_limited"
    assert rl_row["rate_limited_429_rate"] == pytest.approx(1.0)
    assert rl_row["error_rate"] == pytest.approx(1.0)
    assert rl_row["schema_valid_rate"] is None
    timeout_row = rows["ollama"]
    assert timeout_row["status"] == "unreachable"
    assert timeout_row["errors"]["timeout"] == 2
    repair_row = rows["claude"]
    assert repair_row["status"] == "ok"
    assert repair_row["schema_valid_rate"] == pytest.approx(0.0)
    assert repair_row["final_schema_valid_rate"] == pytest.approx(1.0)
    assert repair_row["repair_retries"] == 2
    assert repair_row["repaired_valid"] == 2
    auth_row = rows["other"]
    assert auth_row["status"] == "auth_error"
    assert auth_row["n_attempted"] == 1
    assert auth_row["errors"]["http_error"] == 1
    assert auth_row["routable"] is False
    # Fixtures record provider, model and timestamp; one entry per response.
    assert len(entries) == 6
    for entry in entries:
        assert entry.recorded_at == "2026-12-16T00:00:00+00:00"
        assert entry.prompt_sha256 == prompt.sha256
        assert entry.provider in {"groq", "claude"}
        assert entry.model in {"m-ok", "m-repair"}


def test_select_bench_crops_uses_public_boxes_and_own_photos(tmp_path: Path) -> None:
    from PIL import Image

    from sentinel.eval.manifest import sha256_file

    data_root = tmp_path / "public"
    (data_root / "images").mkdir(parents=True)
    image = np.full((80, 100, 3), 50, dtype=np.uint8)
    Image.fromarray(image).save(data_root / "images" / "a.png")
    digest = sha256_file(data_root / "images" / "a.png")
    manifest = {
        "name": "tiny",
        "license": "CC0",
        "source": "test",
        "classes": ["loose_battery"],
        "files": {"images/a.png": digest},
        "frames": [
            {
                "image": "images/a.png",
                "session": "s1",
                "items": [
                    {
                        "item_id": "b1",
                        "cls": "loose_battery",
                        "box": [10, 10, 50, 40],
                    }
                ],
            }
        ],
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    own_dir = tmp_path / "own"
    own_dir.mkdir()
    Image.fromarray(np.full((60, 90, 3), 20, dtype=np.uint8)).save(own_dir / "p1.png")
    crops, summary = select_bench_crops(
        manifest_path, data_root, own_dir, public_limit=5, own_limit=5, max_side_px=64
    )
    assert summary["public_external"] == 1
    assert summary["own_photos"] == 1
    assert summary["total"] == 2
    assert summary["meets_min_calls"] is False
    assert any("only 2 crops" in note for note in summary["notes"])
    # Own phone photos come first when present.
    assert [crop.source for crop in crops] == ["own_photo", "public_external"]
    assert max(crops[0].crop.width, crops[0].crop.height) <= 64
    public_crop = next(crop for crop in crops if crop.source == "public_external")
    assert public_crop.crop_id.startswith("public:images/a.png:")
    # Missing own dir and missing public manifest give clear notes, not errors.
    crops2, summary2 = select_bench_crops(
        tmp_path / "missing.json", data_root, tmp_path / "nope", public_limit=1, own_limit=1
    )
    assert crops2 == []
    assert summary2["public_external"] == 0
    assert len(summary2["notes"]) == 3


# --- provider config and env ------------------------------------------------


def test_build_provider_clients_reads_env_and_skips_missing_without_leaking() -> None:
    cfg = Config.load("configs/default.yaml")
    environ = {
        "SENTINEL_GROQ_MODEL": "model-g",
        "GROQ_API_KEY": "secret-g",
        "SENTINEL_GEMINI_MODEL": "model-m",
        "GEMINI_API_KEY": "secret-m",
    }
    clients, skipped = build_provider_clients(cfg.verify, environ)
    assert [client.name for client in clients] == ["groq", "gemini"]
    assert [client.model for client in clients] == ["model-g", "model-m"]
    assert any(item["name"] == "ollama" for item in skipped)
    assert all("secret" not in str(item) for item in skipped)
    assert "secret" not in repr(clients)
    # Missing key is skipped with the env var name (no value).
    clients2, skipped2 = build_provider_clients(
        cfg.verify, {"SENTINEL_GROQ_MODEL": "m", "GROQ_API_KEY": "  "}
    )
    assert clients2 == []
    assert any("GROQ_API_KEY" in item["reason"] for item in skipped2)


def test_load_env_file_sets_missing_values_only(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("# comment\nA=one\nB='two words'\nC=three\nD=\n", encoding="utf-8")
    environ = {"C": "already"}
    loaded = load_env_file(env_file, environ)
    assert loaded == ["A", "B"]
    assert environ == {"A": "one", "B": "two words", "C": "already"}
    assert load_env_file(tmp_path / "missing.env", environ) == []


def test_bench_cli_help_runs_without_live_calls() -> None:
    from typer.testing import CliRunner

    from sentinel.cli import app

    result = CliRunner().invoke(app, ["bench-providers", "--help"])
    assert result.exit_code == 0, result.output
    assert "bench" in result.output.lower()
