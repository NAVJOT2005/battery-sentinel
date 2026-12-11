"""Source interface shared by webcam, video file and image folder."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np

from sentinel.config import Config


@dataclass(frozen=True)
class Frame:
    """One decoded frame in RGB order, plus provenance.

    ``path`` is set for file-backed frames so the eval harness can dedupe and
    re-crop without guessing.
    """

    frame_id: int
    timestamp: float
    session: str
    image: np.ndarray
    path: str | None = None

    @property
    def height(self) -> int:
        return int(self.image.shape[0])

    @property
    def width(self) -> int:
        return int(self.image.shape[1])


class FrameSource(ABC):
    """A bounded or unbounded stream of frames."""

    name: str = "source"

    def __init__(self, session: str = "default") -> None:
        self.session = session
        self._frame_id = 0

    @abstractmethod
    def _read(self) -> tuple[np.ndarray, str | None] | None:
        """Return the next (RGB image, path) pair, or None at end of stream."""

    def frames(self) -> Iterator[Frame]:
        while True:
            item = self._read()
            if item is None:
                return
            image, path = item
            yield Frame(
                frame_id=self._frame_id,
                timestamp=float(self._frame_id),
                session=self.session,
                image=image,
                path=path,
            )
            self._frame_id += 1

    def close(self) -> None:  # noqa: B027  # pragma: no cover - optional for file sources
        """Release any handle the source holds. File sources hold none."""

    def __enter__(self) -> FrameSource:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def build_source(config: Config) -> FrameSource:
    """Make the source named in the config."""
    source = config.source
    if source.kind == "folder":
        from sentinel.sources.folder import FolderSource

        assert source.path is not None
        return FolderSource(
            source.path, session=source.session, loop=source.loop, limit=source.limit
        )
    if source.kind == "video":
        from sentinel.sources.video import VideoSource

        assert source.path is not None
        return VideoSource(
            source.path,
            session=source.session,
            fps=source.fps,
            loop=source.loop,
            limit=source.limit,
        )
    if source.kind == "webcam":
        from sentinel.sources.webcam import WebcamSource

        return WebcamSource(
            camera_index=source.camera_index,
            session=source.session,
            fps=source.fps,
            limit=source.limit,
        )
    raise ValueError(f"unsupported source kind: {source.kind!r}")
