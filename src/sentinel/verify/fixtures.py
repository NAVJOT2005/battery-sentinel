"""Recorded verifier replies (fixtures) for tests and offline replay.

Fixtures record provider, model, prompt hash, crop hash, timestamp and raw
reply. Tests and CI replay fixtures only. A fixture client never uses the
network, and a missing fixture is an error, not a live fallback.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from sentinel.verify.providers import PromptRequest, ProviderClient, ProviderError


class _FixtureModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class FixtureEntry(_FixtureModel):
    provider: str = Field(min_length=1)
    model: str = Field(min_length=1)
    recorded_at: str = Field(min_length=1, description="ISO-8601 UTC timestamp.")
    prompt_sha256: str = Field(min_length=64, max_length=64)
    crop_hash: str = Field(min_length=64, max_length=64)
    response: str
    schema_valid: bool = False
    repair: bool = False
    crop_id: str | None = None


def write_fixtures(entries: Iterable[FixtureEntry], path: str | Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    lines = [entry.model_dump_json() for entry in entries]
    target.write_text(("\n".join(lines) + "\n") if lines else "", encoding="utf-8")
    return target


def load_fixtures(path: str | Path) -> list[FixtureEntry]:
    source = Path(path)
    entries: list[FixtureEntry] = []
    for line_number, line in enumerate(source.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            entries.append(FixtureEntry.model_validate_json(line))
        except Exception as exc:  # noqa: BLE001 - report the line number
            raise ValueError(f"bad fixture at line {line_number}: {exc}") from exc
    return entries


class FixtureClient(ProviderClient):
    """Provider client that serves recorded replies. Never calls the network."""

    def __init__(
        self,
        name: str,
        model: str,
        entries: Iterable[FixtureEntry],
        *,
        timeout_s: float = 1.0,
        rpm: int = 600,
    ) -> None:
        self.name = name
        self.model = model
        self.timeout_s = timeout_s
        self.rpm = rpm
        self._entries = [
            entry for entry in entries if entry.provider == name and entry.model == model
        ]
        self.calls: list[PromptRequest] = []

    def complete(self, request: PromptRequest) -> str:
        self.calls.append(request)
        want_repair = request.repair_note is not None
        for entry in self._entries:
            if (
                entry.crop_hash == request.crop_hash
                and entry.prompt_sha256 == request.prompt_sha256
                and entry.repair == want_repair
            ):
                return entry.response
        for entry in self._entries:
            if (
                entry.crop_hash == request.crop_hash
                and entry.prompt_sha256 == request.prompt_sha256
                and not want_repair
            ):
                return entry.response
        raise ProviderError(f"{self.name}: no fixture for this crop and prompt")
