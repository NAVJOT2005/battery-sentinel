"""Versioned prompt file loaded from ``sentinel/verify/prompts``.

The prompt hash is part of the verifier cache key. Changing the prompt file
changes the hash, so old cache entries are ignored.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

DEFAULT_PROMPT_VERSION = "verify_v1"
PROMPT_DIR = Path(__file__).resolve().parent / "prompts"


def prompt_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class PromptTemplate:
    version: str
    text: str
    sha256: str

    @classmethod
    def from_text(cls, text: str, version: str = DEFAULT_PROMPT_VERSION) -> PromptTemplate:
        if not text.strip():
            raise ValueError("prompt text must not be empty")
        return cls(version=version, text=text, sha256=prompt_sha256(text))

    @classmethod
    def load(
        cls, version: str = DEFAULT_PROMPT_VERSION, prompt_dir: Path | None = None
    ) -> PromptTemplate:
        directory = PROMPT_DIR if prompt_dir is None else Path(prompt_dir)
        path = directory / f"{version}.txt"
        if not path.is_file():
            raise FileNotFoundError(f"prompt file not found: {path}")
        return cls.from_text(path.read_text(encoding="utf-8"), version=version)
