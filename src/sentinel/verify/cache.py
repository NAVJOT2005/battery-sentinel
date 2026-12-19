"""Disk cache for verifier outputs, keyed by crop, prompt and provider/model."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import threading
from pathlib import Path
from typing import Any


def cache_key(crop_hash: str, prompt_sha256: str, provider: str, model: str) -> str:
    """Cache key: crop hash + prompt version hash + provider + model."""
    joined = "|".join((crop_hash, prompt_sha256, provider, model))
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()


class CacheStore:
    """Small JSON file cache in one directory. Thread-safe."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def get(self, key: str) -> dict[str, Any] | None:
        target = self.path / f"{key}.json"
        if not target.is_file():
            return None
        with self._lock:
            try:
                return json.loads(target.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                return None

    def put(self, key: str, value: dict[str, Any]) -> None:
        target = self.path / f"{key}.json"
        payload = json.dumps(value, sort_keys=True) + "\n"
        with self._lock:
            self.path.mkdir(parents=True, exist_ok=True)
            fd, tmp_name = tempfile.mkstemp(dir=self.path, suffix=".tmp")
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as handle:
                    handle.write(payload)
                os.replace(tmp_name, target)
            except OSError:
                if os.path.exists(tmp_name):
                    os.remove(tmp_name)
                raise
