"""Minimal provider check: one text-only call per configured provider.

Reports a status class (ok, 401, 403, 429, timeout, error, not_configured) and
a one-line hint. It never prints a key or a full URL. ``--list-models`` also
prints the model IDs the provider lists for the key or host, so model env vars
can be set from real IDs.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

from sentinel.config import ProviderConfig, VerifyConfig
from sentinel.verify.providers import (
    ProviderClient,
    ProviderError,
    ProviderHttpError,
    ProviderRateLimited,
    ProviderTimeout,
    build_provider_clients,
)


@dataclass(frozen=True)
class ProviderCheckRow:
    name: str
    model: str | None
    status: str
    hint: str
    models: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "model": self.model,
            "status": self.status,
            "hint": self.hint,
            "models": list(self.models),
        }


def classify_provider_error(
    exc: ProviderError, name: str, config: ProviderConfig
) -> tuple[str, str]:
    """Return (status class, one-line hint). Never includes a key value."""
    key_env = config.api_key_env or "the API key env var"
    if isinstance(exc, ProviderTimeout):
        return (
            "timeout",
            f"no answer in {config.timeout_s:g}s: raise timeout_s or check the network/host",
        )
    if isinstance(exc, ProviderRateLimited):
        return "429", "rate limited: wait, or lower verify provider rpm"
    if isinstance(exc, ProviderHttpError):
        code = exc.status_code
        if code == 401:
            return "401", f"key rejected: check or rotate {key_env}"
        if code == 403:
            return (
                "403",
                f"key not allowed: check {key_env} and model access for {config.model_env}",
            )
        if code == 429:
            return "429", "rate limited: wait, or lower verify provider rpm"
        if code == 404:
            return "404", f"model or path not found: check the model ID in {config.model_env}"
        return "error", f"HTTP {code} from {name}: check the host, model ID and network"
    return "error", f"request failed for {name}: check the host, model ID and network"


def run_provider_check(
    verify: VerifyConfig,
    environ: Mapping[str, str] | None = None,
    *,
    list_models: bool = False,
    only: set[str] | None = None,
    builder: Callable[..., tuple[list[ProviderClient], list[dict[str, str]]]] | None = None,
) -> list[ProviderCheckRow]:
    """Check each configured provider with one minimal text-only call."""
    env = os.environ if environ is None else environ
    make_clients = build_provider_clients if builder is None else builder
    configs = {provider.name: provider for provider in verify.providers}
    if only is not None:
        verify = verify.model_copy(
            update={"providers": tuple(p for p in verify.providers if p.name in only)}
        )
    clients, skipped = make_clients(verify, env)
    rows: list[ProviderCheckRow] = []
    for item in skipped:
        name = str(item["name"])
        config = configs.get(name)
        reason = str(item.get("reason", "not configured"))
        key_env = config.api_key_env if config is not None else None
        hint = f"{reason}. Set it in .env (see .env.example for where to find the model ID)"
        if key_env:
            hint = f"{reason}. Set it in .env (key env {key_env})"
        rows.append(ProviderCheckRow(name=name, model=None, status="not_configured", hint=hint))
    for client in clients:
        config = configs.get(client.name)
        try:
            client.ping_text()
        except ProviderError as exc:
            if config is None:
                rows.append(
                    ProviderCheckRow(
                        name=client.name,
                        model=client.model,
                        status="error",
                        hint="request failed: check the host, model ID and network",
                    )
                )
            else:
                status, hint = classify_provider_error(exc, client.name, config)
                rows.append(
                    ProviderCheckRow(name=client.name, model=client.model, status=status, hint=hint)
                )
            continue
        models: tuple[str, ...] = ()
        hint = "ready"
        status = "ok"
        if list_models:
            try:
                models = tuple(client.list_models())
                hint = f"ready; {len(models)} model ID(s) listed"
            except ProviderError as exc:
                if config is not None:
                    status, hint = classify_provider_error(exc, client.name, config)
                else:
                    status, hint = "error", "could not list model IDs"
        rows.append(
            ProviderCheckRow(
                name=client.name, model=client.model, status=status, hint=hint, models=models
            )
        )
    return rows


__all__ = [
    "ProviderCheckRow",
    "classify_provider_error",
    "run_provider_check",
]
