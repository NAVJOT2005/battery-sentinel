"""Webcam source. Needs opencv-python (install the ``vision`` extra)."""

from __future__ import annotations

import numpy as np

from sentinel.sources.base import FrameSource
from sentinel.sources.video import _require_cv2


class WebcamSource(FrameSource):
    """Frames from a local camera."""

    name = "webcam"

    def __init__(
        self,
        camera_index: int = 0,
        session: str = "default",
        fps: float = 0.0,
        limit: int | None = None,
    ) -> None:
        super().__init__(session=session)
        cv2 = _require_cv2()
        self.capture = cv2.VideoCapture(camera_index)
        if not self.capture.isOpened():
            raise ValueError(f"could not open camera index {camera_index}")
        self.limit = limit
        if fps > 0:
            self.capture.set(cv2.CAP_PROP_FPS, fps)

    def _read(self) -> tuple[np.ndarray, str | None] | None:
        cv2 = _require_cv2()
        if self.limit is not None and self._frame_id >= self.limit:
            return None
        ok, frame = self.capture.read()
        if not ok:
            return None
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), None

    def close(self) -> None:
        self.capture.release()
