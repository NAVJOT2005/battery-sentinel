"""Annotated frames and video output for the live Tier-1 view.

Annotation uses Pillow, so it works without OpenCV and is deterministic. Video
writing uses OpenCV (the ``vision`` extra).
"""

from __future__ import annotations

import sys
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from sentinel.live.engine import FrameResult
from sentinel.schemas import ItemType

COLORS: dict[ItemType, tuple[int, int, int]] = {
    ItemType.LOOSE_BATTERY: (220, 40, 40),
    ItemType.BATTERY_DEVICE: (230, 120, 20),
    ItemType.LOOKALIKE: (110, 110, 110),
    ItemType.UNKNOWN: (60, 60, 60),
}


def annotate_frame(image: np.ndarray, result: FrameResult) -> np.ndarray:
    """Draw active tracks, labels and alert boxes on one RGB frame."""
    canvas = Image.fromarray(image).convert("RGB")
    draw = ImageDraw.Draw(canvas)
    alert_tracks = {alert.track_id for alert in result.alerts}
    for track in result.tracks:
        color = COLORS.get(track.class_name, COLORS[ItemType.UNKNOWN])
        box = track.bbox
        width = 3 if track.track_id in alert_tracks else 2
        draw.rectangle((box.x1, box.y1, box.x2, box.y2), outline=color, width=width)
        label = f"#{track.track_id} {track.class_name.value} {track.best_score:.2f}"
        if track.track_id in alert_tracks:
            label = f"ALERT {label}"
        text_y = max(0, int(box.y1) - 11)
        draw.text((int(box.x1) + 2, text_y), label, fill=color)
    header = f"frame {result.frame_id} | tracks {len(result.tracks)} | alerts {len(result.alerts)}"
    draw.rectangle((0, 0, max(120, 8 * len(header)), 12), fill=(0, 0, 0))
    draw.text((3, 1), header, fill=(255, 255, 255))
    return np.asarray(canvas)


def _open_writer(cv2: Any, target: Path, fps: float, width: int, height: int) -> Any:
    """Open an MP4 writer: H.264 (avc1) first, then MPEG-4 (mp4v)."""
    candidates: list[tuple[int, str]] = []
    if sys.platform == "win32" and hasattr(cv2, "CAP_MSMF"):
        # Windows Media Foundation writes H.264 without the OpenH264 DLL.
        candidates.append((cv2.CAP_MSMF, "avc1"))
    candidates.append((cv2.CAP_ANY, "avc1"))
    candidates.append((cv2.CAP_ANY, "mp4v"))
    for backend, name in candidates:
        writer = cv2.VideoWriter(
            str(target), backend, cv2.VideoWriter_fourcc(*name), float(fps), (width, height)
        )
        if writer.isOpened():
            return writer
        writer.release()
    return None


def write_video(frames: Iterable[np.ndarray], path: str | Path, fps: float = 10.0) -> Path:
    """Write RGB frames to an MP4 file with OpenCV (H.264 when available)."""
    try:
        import cv2
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError(
            "opencv-python is needed to write video: pip install -e '.[vision]'"
        ) from exc
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    writer = None
    try:
        for frame in frames:
            if writer is None:
                height, width = int(frame.shape[0]), int(frame.shape[1])
                writer = _open_writer(cv2, target, fps, width, height)
                if writer is None:
                    raise OSError(f"could not open video writer for {target}")
            writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    finally:
        if writer is not None:
            writer.release()
    return target


def write_contact_sheet(
    frames: Iterable[np.ndarray],
    path: str | Path,
    *,
    cols: int = 4,
    thumb_width: int = 320,
) -> Path:
    """Write a grid of annotated frames to one PNG for quick session review."""
    if cols < 1:
        raise ValueError("cols must be >= 1")
    if thumb_width < 16:
        raise ValueError("thumb_width must be >= 16")
    images = [Image.fromarray(frame).convert("RGB") for frame in frames]
    if not images:
        raise ValueError("no frames to put on a contact sheet")
    thumbs: list[Image.Image] = []
    for image in images:
        scale = thumb_width / image.width
        height = max(1, int(round(image.height * scale)))
        thumbs.append(image.resize((thumb_width, height), Image.LANCZOS))
    cell_h = max(thumb.height for thumb in thumbs)
    gap = 4
    rows = (len(thumbs) + cols - 1) // cols
    sheet = Image.new(
        "RGB",
        (cols * thumb_width + (cols + 1) * gap, rows * cell_h + (rows + 1) * gap),
        (20, 20, 20),
    )
    for index, thumb in enumerate(thumbs):
        row, col = divmod(index, cols)
        x = gap + col * (thumb_width + gap)
        y = gap + row * (cell_h + gap)
        sheet.paste(thumb, (x, y))
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(target)
    return target


def write_frame_pngs(frames: Iterable[np.ndarray], directory: str | Path) -> list[Path]:
    """Save annotated RGB frames as PNG files in sorted order."""
    out = Path(directory)
    out.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for index, frame in enumerate(frames, start=1):
        path = out / f"frame_{index:06d}.png"
        Image.fromarray(frame).save(path)
        paths.append(path)
    return paths
