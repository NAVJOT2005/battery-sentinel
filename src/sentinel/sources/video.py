"""Video-file source. Needs opencv-python (install the ``vision`` extra)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from sentinel.sources.base import FrameSource


def _require_cv2():  # type: ignore[no-untyped-def]
    try:
        import cv2
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError(
            "opencv-python is needed for video and webcam sources: pip install -e '.[vision]'"
        ) from exc
    return cv2


class VideoSource(FrameSource):
    """Frames from a video file, decoded with OpenCV."""

    name = "video"

    def __init__(
        self,
        path: str | Path,
        session: str = "default",
        fps: float = 0.0,
        loop: bool = False,
        limit: int | None = None,
    ) -> None:
        super().__init__(session=session)
        cv2 = _require_cv2()
        self.path = Path(path)
        if not self.path.is_file():
            raise FileNotFoundError(f"video file not found: {self.path}")
        self.capture = cv2.VideoCapture(str(self.path))
        if not self.capture.isOpened():
            raise ValueError(f"could not open video file: {self.path}")
        self.step = fps
        self.loop = loop
        self.limit = limit

    def _read(self) -> tuple[np.ndarray, str | None] | None:
        cv2 = _require_cv2()
        if self.limit is not None and self._frame_id >= self.limit:
            return None
        ok, frame = self.capture.read()
        if not ok:
            if not self.loop:
                return None
            self.capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = self.capture.read()
            if not ok:
                return None
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), str(self.path)

    def close(self) -> None:
        self.capture.release()
