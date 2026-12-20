"""Tier 2 verifier: prompt, crops, providers, router, cache, queue, fixtures."""

from __future__ import annotations

import os
from collections.abc import Mapping
from logging import Logger
from typing import Any

from sentinel.config import Config
from sentinel.verify.cache import CacheStore, cache_key
from sentinel.verify.check import ProviderCheckRow, run_provider_check
from sentinel.verify.crop import Crop, crop_from_image, extract_crop
from sentinel.verify.fixtures import (
    FixtureClient,
    FixtureEntry,
    load_fixtures,
    write_fixtures,
)
from sentinel.verify.parse import SchemaError, apply_guardrails, parse_verifier_output
from sentinel.verify.prompt import DEFAULT_PROMPT_VERSION, PromptTemplate
from sentinel.verify.providers import (
    ClaudeClient,
    GeminiClient,
    GroqClient,
    OllamaClient,
    PromptRequest,
    ProviderClient,
    ProviderError,
    ProviderHttpError,
    ProviderRateLimited,
    ProviderTimeout,
    build_provider_clients,
)
from sentinel.verify.queue import (
    PRIORITY_HIGH,
    PRIORITY_LOW,
    VerifyQueue,
    VerifyResult,
    VerifyTask,
)
from sentinel.verify.router import (
    CircuitBreaker,
    Router,
    TokenBucket,
    VerifyOutcome,
)


def build_verify_queue_from_config(
    config: Config,
    *,
    environ: Mapping[str, str] | None = None,
    logger_: Logger | None = None,
) -> tuple[VerifyQueue | None, dict[str, Any]]:
    """Build the verifier queue for live use. Returns (queue or None, info)."""
    env = os.environ if environ is None else environ
    prompt = PromptTemplate.load()
    clients, skipped = build_provider_clients(config.verify, env)
    info: dict[str, Any] = {
        "prompt_version": prompt.version,
        "prompt_sha256": prompt.sha256,
        "providers": [client.name for client in clients],
        "skipped": skipped,
    }
    if not clients:
        return None, info
    cache = CacheStore(config.verify.cache_path)
    router = Router(
        clients,
        prompt=prompt,
        cache=cache,
        breaker=config.verify.breaker,
        retries=config.verify.retries,
        trigger_high=config.verify.trigger_high,
    )
    queue = VerifyQueue(router, max_queue=config.live.max_queue, logger_=logger_)
    return queue, info


__all__ = [
    "DEFAULT_PROMPT_VERSION",
    "PRIORITY_HIGH",
    "PRIORITY_LOW",
    "CacheStore",
    "CircuitBreaker",
    "ClaudeClient",
    "Crop",
    "FixtureClient",
    "FixtureEntry",
    "GeminiClient",
    "GroqClient",
    "OllamaClient",
    "PromptRequest",
    "PromptTemplate",
    "ProviderCheckRow",
    "ProviderClient",
    "ProviderError",
    "ProviderHttpError",
    "ProviderRateLimited",
    "ProviderTimeout",
    "Router",
    "SchemaError",
    "TokenBucket",
    "VerifyOutcome",
    "VerifyQueue",
    "VerifyResult",
    "VerifyTask",
    "apply_guardrails",
    "build_provider_clients",
    "build_verify_queue_from_config",
    "cache_key",
    "crop_from_image",
    "extract_crop",
    "load_fixtures",
    "parse_verifier_output",
    "run_provider_check",
    "write_fixtures",
]
