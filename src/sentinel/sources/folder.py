"""Image-folder source. Used by tests, the smoke run and the replay demo."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from sentinel.sources.base import FrameSource

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


class FolderSource(FrameSource):
    """Frames from the images in a folder, in sorted name order."""

    name = "folder"

    def __init__(
        self,
        path: str | Path,
        session: str = "default",
        loop: bool = False,
        limit: int | None = None,
    ) -> None:
        super().__init__(session=session)
        self.root = Path(path)
        if not self.root.is_dir():
            raise FileNotFoundError(f"folder source path is not a directory: {self.root}")
        self.loop = loop
        self.limit = limit
        self._paths = sorted(
            p for p in self.root.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
        )
        if not self._paths:
            raise ValueError(f"no image files found in {self.root}")
        self._index = 0
        self._passes = 0

    def _read(self) -> tuple[np.ndarray, str | None] | None:
        if self.limit is not None and self._frame_id >= self.limit:
            return None
        if self._index >= len(self._paths):
            if not self.loop:
                return None
            self._index = 0
            self._passes += 1
        path = self._paths[self._index]
        self._index += 1
        with Image.open(path) as handle:
            rgb = np.asarray(handle.convert("RGB"))
        return rgb, str(path)

    def describe(self) -> str:
        return f"folder source: {len(self._paths)} images in {self.root}"
