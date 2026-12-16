"""Draft prelabels for a capture session with the zero-shot detector.

Prelabels are hints for the person who labels. They are not ground truth and
must not enter an evaluation manifest until a person corrects them.

Outputs inside the session folder by default:
    prelabels/<stem>.txt   YOLO format (class cx cy w h, normalised)
    prelabels.json         draft boxes in pixels with scores and counts

Usage:
    python scripts/prelabel.py --session-dir data/captures/session_2026_12_17_a \\
        --config configs/baseline_public.yaml --min-conf 0.05
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from sentinel.config import Config
from sentinel.detect import build_detector
from sentinel.detect.base import Detector
from sentinel.schemas import Detection

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def yolo_lines(
    detections: Sequence[Detection],
    width: int,
    height: int,
    classes: Sequence[str],
) -> list[str]:
    """Convert detections to YOLO label lines. Deterministic order."""
    if width <= 0 or height <= 0:
        raise ValueError("image width and height must be positive")
    order = {name: index for index, name in enumerate(classes)}
    filtered = [det for det in detections if det.class_name.value in order]
    filtered.sort(
        key=lambda det: (
            order[det.class_name.value],
            -det.score,
            det.bbox.x1,
            det.bbox.y1,
            det.bbox.x2,
            det.bbox.y2,
        )
    )
    lines: list[str] = []
    for det in filtered:
        box = det.bbox
        cx = ((box.x1 + box.x2) / 2.0) / width
        cy = ((box.y1 + box.y2) / 2.0) / height
        bw = (box.x2 - box.x1) / width
        bh = (box.y2 - box.y1) / height
        if bw <= 0 or bh <= 0:
            continue
        cx = min(max(cx, 0.0), 1.0)
        cy = min(max(cy, 0.0), 1.0)
        bw = min(max(bw, 0.0), 1.0)
        bh = min(max(bh, 0.0), 1.0)
        lines.append(f"{order[det.class_name.value]} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    return lines


def prelabel_session(
    session_dir: str | Path,
    detector: Detector,
    classes: Sequence[str],
    min_conf: float = 0.05,
    out_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Run ``detector`` on every image in ``session_dir/images`` and write drafts."""
    base = Path(session_dir)
    images_dir = base / "images"
    if not images_dir.is_dir():
        raise FileNotFoundError(f"session has no images folder: {images_dir}")
    images = sorted(
        path
        for path in images_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )
    if not images:
        raise ValueError(f"no images in {images_dir}")
    out = Path(out_dir) if out_dir is not None else base / "prelabels"
    (out / "labels").mkdir(parents=True, exist_ok=True)
    items: list[dict[str, Any]] = []
    counts = {name: 0 for name in classes}
    for frame_id, path in enumerate(images):
        with Image.open(path) as handle:
            rgb = np.asarray(handle.convert("RGB"))
        height, width = int(rgb.shape[0]), int(rgb.shape[1])
        detections = detector.predict(rgb, frame_id=frame_id)
        kept = [det for det in detections if det.score >= min_conf]
        rel_image = path.relative_to(base).as_posix()
        lines = yolo_lines(kept, width, height, classes)
        (out / "labels" / f"{path.stem}.txt").write_text(
            ("\n".join(lines) + "\n") if lines else "",
            encoding="utf-8",
        )
        for det in kept:
            if det.class_name.value not in counts:
                continue
            counts[det.class_name.value] += 1
            items.append(
                {
                    "image": rel_image,
                    "cls": det.class_name.value,
                    "score": round(float(det.score), 4),
                    "box": [
                        round(det.bbox.x1, 2),
                        round(det.bbox.y1, 2),
                        round(det.bbox.x2, 2),
                        round(det.bbox.y2, 2),
                    ],
                }
            )
    low_count_classes = [name for name, count in counts.items() if count <= 1]
    summary: dict[str, Any] = {
        "kind": "prelabel_draft",
        "session": base.name,
        "note": (
            "Draft detector hints only. A person must correct every box and class "
            "before this becomes ground truth."
        ),
        "classes": list(classes),
        "n_images": len(images),
        "counts": counts,
        "single_instance_classes": low_count_classes,
        "items": items,
    }
    (out / "prelabels.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Zero-shot draft prelabels for a session.")
    parser.add_argument("--session-dir", required=True, type=Path)
    parser.add_argument("--config", type=Path, default=Path("configs/baseline_public.yaml"))
    parser.add_argument("--min-conf", type=float, default=0.05)
    parser.add_argument("--out-dir", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    cfg = Config.load(args.config)
    detector = build_detector(cfg)
    summary = prelabel_session(
        args.session_dir,
        detector,
        cfg.detector.classes,
        min_conf=args.min_conf,
        out_dir=args.out_dir,
    )
    print(f"prelabels written for {summary['n_images']} image(s)")
    for name, count in summary["counts"].items():
        print(f"  {name}: {count}")
    if summary["single_instance_classes"]:
        print(
            "classes with 1 or 0 draft detections: "
            + ", ".join(summary["single_instance_classes"])
            + ". Check the real count and record single-instance classes in LIMITATIONS.md."
        )
    print("Correct the prelabels by hand. They are hints, not ground truth.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
