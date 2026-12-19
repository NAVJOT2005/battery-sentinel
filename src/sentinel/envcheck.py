"""Startup check for provider environment variables.

It prints whether each provider has its key and model name present. It never
prints a value, so a log or terminal capture cannot leak a secret.
"""

from __future__ import annotations

import os
from collections.abc import Mapping, MutableMapping
from dataclasses import dataclass
from pathlib import Path

from sentinel.config import Config


def load_env_file(
    path: str | Path = ".env", environ: MutableMapping[str, str] | None = None
) -> list[str]:
    """Read KEY=VALUE lines into the environment without overriding set values.

    Used by explicit live commands (bench, live verify). Returns the names that
    were set. Values are never printed or logged.
    """
    source = Path(path)
    if not source.is_file():
        return []
    target: MutableMapping[str, str] = os.environ if environ is None else environ
    loaded: list[str] = []
    for line in source.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, _, value = stripped.partition("=")
        key = key.strip()
        if key.startswith("export "):
            key = key[len("export ") :].strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        if not key or not value:
            continue
        if not (target.get(key) or "").strip():
            target[key] = value
            loaded.append(key)
    return loaded


@dataclass(frozen=True)
class ProviderEnvStatus:
    name: str
    api_key_env: str | None
    key_present: bool | None  # None means the provider does not use a key (Ollama)
    model_env: str
    model_present: bool


def _is_set(environ: Mapping[str, str], name: str | None) -> bool:
    if name is None:
        return False
    return bool((environ.get(name) or "").strip())


def provider_env_status(
    config: Config, environ: Mapping[str, str] | None = None
) -> list[ProviderEnvStatus]:
    """Return key and model presence for every configured provider. No values."""
    env = os.environ if environ is None else environ
    statuses: list[ProviderEnvStatus] = []
    for provider in config.verify.providers:
        key_present: bool | None = (
            None if provider.api_key_env is None else _is_set(env, provider.api_key_env)
        )
        statuses.append(
            ProviderEnvStatus(
                name=provider.name,
                api_key_env=provider.api_key_env,
                key_present=key_present,
                model_env=provider.model_env,
                model_present=_is_set(env, provider.model_env),
            )
        )
    return statuses


def format_provider_env_status(statuses: list[ProviderEnvStatus]) -> str:
    """One line per provider: key and model presence only, never values."""
    if not statuses:
        return "providers: none configured"
    parts: list[str] = []
    for status in statuses:
        key = (
            "n/a" if status.key_present is None else ("present" if status.key_present else "absent")
        )
        model = "set" if status.model_present else "unset"
        parts.append(f"{status.name}: key={key}, model={model}")
    return "providers: " + " | ".join(parts)
