"""Verifier router: token bucket, breaker, cache, failover and guardrails.

Order is the configured provider order (cloud first, Ollama last). Rules:
- timeout / 429 / HTTP error: fail over at once, no retry on the same provider
- invalid JSON/schema: one repair retry on the same provider
- cache hit: no provider call
- all providers fail: verdict ``inspect`` with reason ``provider_unavailable``
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from sentinel.config import BreakerConfig
from sentinel.schemas import ItemType, Verdict, VerifierOutput
from sentinel.verify.cache import CacheStore, cache_key
from sentinel.verify.crop import Crop
from sentinel.verify.parse import SchemaError, apply_guardrails, parse_verifier_output
from sentinel.verify.prompt import PromptTemplate
from sentinel.verify.providers import (
    PromptRequest,
    ProviderClient,
    ProviderError,
    ProviderRateLimited,
    ProviderTimeout,
)

REPAIR_NOTE = (
    "Your last reply was not valid JSON for the required schema. "
    "Reply again with JSON only and exactly these keys: "
    "verdict, item_type, evidence_visible, confidence, reason."
)


class TokenBucket:
    """Per-provider token bucket from rpm. Thread-safe for one router thread."""

    def __init__(self, rpm: int, clock: Callable[[], float] = time.monotonic) -> None:
        if rpm < 1:
            raise ValueError("rpm must be >= 1")
        self.rpm = rpm
        self.capacity = float(rpm)
        self.tokens = float(rpm)
        self.refill_per_s = rpm / 60.0
        self._clock = clock
        self._last = clock()

    def _refill(self) -> None:
        now = self._clock()
        elapsed = max(0.0, now - self._last)
        self._last = now
        self.tokens = min(self.capacity, self.tokens + elapsed * self.refill_per_s)

    def try_take(self) -> bool:
        self._refill()
        if self.tokens >= 1.0:
            self.tokens -= 1.0
            return True
        return False

    def wait_time_s(self) -> float:
        """Seconds until one token is available (0 if available now)."""
        self._refill()
        if self.tokens >= 1.0:
            return 0.0
        return (1.0 - self.tokens) / self.refill_per_s


class CircuitBreaker:
    """Open after ``failures`` consecutive failures; allow one probe after cooldown."""

    def __init__(
        self,
        failures: int,
        cooldown_s: float,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if failures < 1:
            raise ValueError("failures must be >= 1")
        if cooldown_s < 0:
            raise ValueError("cooldown_s must be >= 0")
        self.failures = failures
        self.cooldown_s = cooldown_s
        self._clock = clock
        self._count = 0
        self._opened_until: float | None = None
        self._probe_in_flight = False

    @property
    def is_open(self) -> bool:
        if self._opened_until is None:
            return False
        return self._clock() < self._opened_until

    def allow(self) -> bool:
        """True if a call may go out now. After cooldown, one probe is allowed."""
        now = self._clock()
        if self._opened_until is None:
            return True
        if now < self._opened_until:
            return False
        if self._probe_in_flight:
            return False
        self._probe_in_flight = True
        return True

    def record_success(self) -> None:
        self._count = 0
        self._opened_until = None
        self._probe_in_flight = False

    def record_failure(self) -> None:
        was_open = self._opened_until is not None
        self._probe_in_flight = False
        if was_open:
            # Half-open probe failed: stay open for another cooldown.
            self._opened_until = self._clock() + self.cooldown_s
            return
        self._count += 1
        if self._count >= self.failures:
            self._opened_until = self._clock() + self.cooldown_s
            self._count = 0


@dataclass
class VerifyOutcome:
    """Result of one verifier request, including routing details."""

    verdict: Verdict
    item_type: ItemType
    evidence_visible: str
    confidence: float
    reason: str
    provider_used: str
    model: str
    latency_ms: float
    time_to_verdict_ms: float
    cache_hit: bool = False
    prompt_sha256: str = ""
    guardrail: str | None = None
    attempts: list[dict[str, Any]] = field(default_factory=list)
    raw_reply: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict.value,
            "item_type": self.item_type.value,
            "evidence_visible": self.evidence_visible,
            "confidence": self.confidence,
            "reason": self.reason,
            "provider_used": self.provider_used,
            "model": self.model,
            "latency_ms": round(self.latency_ms, 3),
            "time_to_verdict_ms": round(self.time_to_verdict_ms, 3),
            "cache_hit": self.cache_hit,
            "prompt_sha256": self.prompt_sha256,
            "guardrail": self.guardrail,
            "attempts": self.attempts,
        }


def _cached_output(data: dict[str, Any]) -> VerifierOutput:
    return VerifierOutput.model_validate(
        {
            "verdict": data["verdict"],
            "item_type": data["item_type"],
            "evidence_visible": data["evidence_visible"],
            "confidence": data["confidence"],
            "reason": data["reason"],
        }
    )


class Router:
    """Route one crop through the configured providers and return a verdict."""

    def __init__(
        self,
        clients: Sequence[ProviderClient],
        *,
        prompt: PromptTemplate,
        cache: CacheStore | None = None,
        breaker: BreakerConfig | None = None,
        retries: int = 1,
        trigger_high: float = 0.75,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if retries < 0 or retries > 1:
            raise ValueError("retries must be 0 or 1")
        self.clients = list(clients)
        self.prompt = prompt
        self.cache = cache
        self.retries = retries
        self.trigger_high = trigger_high
        self._clock = clock
        breaker_cfg = breaker or BreakerConfig()
        self._buckets = {client.name: TokenBucket(client.rpm, clock) for client in self.clients}
        self._breakers = {
            client.name: CircuitBreaker(breaker_cfg.failures, breaker_cfg.cooldown_s, clock)
            for client in self.clients
        }

    def cache_key_for(self, client: ProviderClient, crop: Crop) -> str:
        return cache_key(crop.crop_hash, self.prompt.sha256, client.name, client.model)

    def _cached_outcome(
        self,
        data: dict[str, Any],
        client: ProviderClient,
        crop: Crop,
        detector_score: float,
        started: float,
        detected_monotonic: float | None,
    ) -> VerifyOutcome:
        raw = _cached_output(data)
        output, guardrail = apply_guardrails(raw, detector_score, self.trigger_high)
        now = self._clock()
        latency_ms = max(0.0, (now - started) * 1000.0)
        ttv = (
            max(0.0, (now - detected_monotonic) * 1000.0)
            if detected_monotonic is not None
            else latency_ms
        )
        return VerifyOutcome(
            verdict=output.verdict,
            item_type=output.item_type,
            evidence_visible=output.evidence_visible,
            confidence=output.confidence,
            reason=output.reason,
            provider_used=client.name,
            model=client.model,
            latency_ms=latency_ms,
            time_to_verdict_ms=ttv,
            cache_hit=True,
            prompt_sha256=self.prompt.sha256,
            guardrail=guardrail,
            attempts=[{"provider": client.name, "model": client.model, "status": "cache_hit"}],
        )

    def verify(
        self,
        crop: Crop,
        *,
        detector_score: float,
        detector_class: ItemType = ItemType.UNKNOWN,
        detected_monotonic: float | None = None,
    ) -> VerifyOutcome:
        """Verify one crop. Never raises for provider failures."""
        del detector_class  # reserved for future routing rules
        started = self._clock()
        attempts: list[dict[str, Any]] = []
        for client in self.clients:
            key = self.cache_key_for(client, crop)
            if self.cache is not None:
                cached = self.cache.get(key)
                if cached is not None:
                    try:
                        return self._cached_outcome(
                            cached, client, crop, detector_score, started, detected_monotonic
                        )
                    except Exception:  # noqa: BLE001 - corrupt cache entry: ignore it
                        pass
            breaker = self._breakers[client.name]
            if not breaker.allow():
                attempts.append(
                    {"provider": client.name, "model": client.model, "status": "breaker_open"}
                )
                continue
            if not self._buckets[client.name].try_take():
                attempts.append(
                    {
                        "provider": client.name,
                        "model": client.model,
                        "status": "local_rate_limited",
                    }
                )
                continue
            request = PromptRequest(
                prompt_text=self.prompt.text,
                image_png=crop.png_bytes,
                crop_hash=crop.crop_hash,
                prompt_sha256=self.prompt.sha256,
            )
            output: VerifierOutput | None = None
            repair_used = False
            while True:
                try:
                    text = client.complete(
                        PromptRequest(
                            prompt_text=request.prompt_text,
                            image_png=request.image_png,
                            crop_hash=request.crop_hash,
                            prompt_sha256=request.prompt_sha256,
                            repair_note=REPAIR_NOTE if repair_used else None,
                        )
                    )
                except ProviderTimeout:
                    breaker.record_failure()
                    attempts.append(
                        {"provider": client.name, "model": client.model, "status": "timeout"}
                    )
                    break
                except ProviderRateLimited:
                    breaker.record_failure()
                    attempts.append(
                        {
                            "provider": client.name,
                            "model": client.model,
                            "status": "rate_limited",
                        }
                    )
                    break
                except ProviderError:
                    breaker.record_failure()
                    attempts.append(
                        {"provider": client.name, "model": client.model, "status": "error"}
                    )
                    break
                try:
                    output = parse_verifier_output(text)
                    break
                except SchemaError:
                    attempts.append(
                        {
                            "provider": client.name,
                            "model": client.model,
                            "status": "schema_invalid",
                            "repair": repair_used,
                        }
                    )
                    if not repair_used and self.retries >= 1:
                        repair_used = True
                        continue
                    breaker.record_failure()
                    output = None
                    break
            if output is None:
                continue
            breaker.record_success()
            if self.cache is not None:
                self.cache.put(
                    key,
                    {
                        "verdict": output.verdict.value,
                        "item_type": output.item_type.value,
                        "evidence_visible": output.evidence_visible,
                        "confidence": output.confidence,
                        "reason": output.reason,
                    },
                )
            final, guardrail = apply_guardrails(output, detector_score, self.trigger_high)
            now = self._clock()
            latency_ms = max(0.0, (now - started) * 1000.0)
            ttv = (
                max(0.0, (now - detected_monotonic) * 1000.0)
                if detected_monotonic is not None
                else latency_ms
            )
            attempts.append(
                {
                    "provider": client.name,
                    "model": client.model,
                    "status": "ok",
                    "repair_used": repair_used,
                }
            )
            return VerifyOutcome(
                verdict=final.verdict,
                item_type=final.item_type,
                evidence_visible=final.evidence_visible,
                confidence=final.confidence,
                reason=final.reason,
                provider_used=client.name,
                model=client.model,
                latency_ms=latency_ms,
                time_to_verdict_ms=ttv,
                cache_hit=False,
                prompt_sha256=self.prompt.sha256,
                guardrail=guardrail,
                attempts=attempts,
                raw_reply=text,
            )

        now = self._clock()
        latency_ms = max(0.0, (now - started) * 1000.0)
        ttv = (
            max(0.0, (now - detected_monotonic) * 1000.0)
            if detected_monotonic is not None
            else latency_ms
        )
        if not self.clients:
            attempts.append({"provider": "none", "model": "", "status": "no_providers"})
        return VerifyOutcome(
            verdict=Verdict.INSPECT,
            item_type=ItemType.UNKNOWN,
            evidence_visible="",
            confidence=0.0,
            reason="provider_unavailable",
            provider_used="none",
            model="",
            latency_ms=latency_ms,
            time_to_verdict_ms=ttv,
            cache_hit=False,
            prompt_sha256=self.prompt.sha256,
            guardrail=None,
            attempts=attempts,
        )

    def close(self) -> None:
        for client in self.clients:
            client.close()
