"""Capture helpers: session folders, video to frames, and a SHA-256 manifest.

Use one session folder per recording session. A session looks like this::

    data/captures/<session>/
        capture.json     # session name, UTC date, notes
        images/          # frame_000001.png, ...
        manifest.json    # SHA-256 of every frame image (+ source video hash)

The session folder is the unit for a train/test split. All frames of a session
stay together. ``manifest.json`` is a capture manifest, not a ground-truth
evaluation manifest.

Usage:
    python scripts/capture.py new-session --session session_2026_12_17_a
    python scripts/capture.py from-video --session session_2026_12_17_a \\
        --video phone_video.mp4 --fps 2 --max-side 1280
    python scripts/capture.py manifest --session session_2026_12_17_a
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

DEFAULT_ROOT = Path("data/captures")
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
_SESSION_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_session_name(name: str) -> str:
    """Reject path tricks and empty names. Use a plain folder name."""
    if not _SESSION_RE.match(name) or ".." in name:
        raise ValueError(
            f"invalid session name {name!r}: use letters, digits, dot, dash or underscore"
        )
    return name


def create_session(root: str | Path, session: str, notes: str | None = None) -> Path:
    """Create ``<root>/<session>/images`` and a small capture.json if missing."""
    validate_session_name(session)
    session_dir = Path(root) / session
    (session_dir / "images").mkdir(parents=True, exist_ok=True)
    meta_path = session_dir / "capture.json"
    if not meta_path.exists():
        meta = {
            "session": session,
            "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
            "notes": notes or "",
        }
        meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return session_dir


def select_frame_indices(
    total_frames: int,
    source_fps: float,
    sample_fps: float,
    start_s: float = 0.0,
    end_s: float | None = None,
) -> list[int]:
    """Pick frame indices to keep at ``sample_fps`` from a video at ``source_fps``."""
    if total_frames <= 0:
        return []
    if sample_fps <= 0:
        raise ValueError("sample_fps must be greater than 0")
    if source_fps <= 0:
        return list(range(total_frames))
    start = max(0, int(round(start_s * source_fps)))
    end = total_frames if end_s is None else min(total_frames, int(round(end_s * source_fps)))
    if start >= end:
        return []
    step = source_fps / sample_fps
    indices: list[int] = []
    position = float(start)
    while position < end - 1e-9:
        index = int(round(position))
        if not indices or indices[-1] != index:
            indices.append(index)
        position += step
    return [index for index in indices if index < total_frames]


def extract_video(
    video: str | Path,
    session_dir: Path,
    sample_fps: float = 2.0,
    max_side: int | None = 1280,
    start_s: float = 0.0,
    end_s: float | None = None,
) -> list[dict[str, Any]]:
    """Extract frames from a video into ``session_dir/images`` as PNG files.

    Returns per-frame metadata: image path, SHA-256, source frame index, time.
    Needs opencv-python (the ``vision`` extra).
    """
    try:
        import cv2
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError(
            "opencv-python is needed to read video: pip install -e '.[vision]'"
        ) from exc
    from PIL import Image

    video_path = Path(video)
    if not video_path.is_file():
        raise FileNotFoundError(f"video not found: {video_path}")
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise ValueError(f"could not open video: {video_path}")
    source_fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
    images_dir = session_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    entries: list[dict[str, Any]] = []
    next_out = 1
    frame_index = 0
    next_time = max(0.0, start_s)
    step = 1.0 / sample_fps
    try:
        while True:
            ok, frame_bgr = capture.read()
            if not ok:
                break
            time_s = frame_index / source_fps if source_fps > 0 else float(frame_index)
            keep = time_s >= next_time - 1e-9
            if end_s is not None and time_s > end_s + 1e-9:
                break
            if keep:
                rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                image = Image.fromarray(rgb)
                if max_side is not None and max(image.size) > max_side:
                    scale = max_side / max(image.size)
                    new_size = (
                        max(1, int(round(image.width * scale))),
                        max(1, int(round(image.height * scale))),
                    )
                    image = image.resize(new_size, Image.Resampling.LANCZOS)
                rel = f"images/frame_{next_out:06d}.png"
                out_path = session_dir / rel
                image.save(out_path)
                entries.append(
                    {
                        "image": rel,
                        "sha256": sha256_file(out_path),
                        "source_frame": frame_index,
                        "time_s": round(time_s, 3),
                    }
                )
                next_out += 1
                next_time += step
            frame_index += 1
    finally:
        capture.release()
    return entries


def build_capture_manifest(
    session_dir: str | Path,
    source: str = "",
    video: dict[str, Any] | None = None,
    frame_meta: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Hash every image in ``session_dir/images`` and build a capture manifest."""
    base = Path(session_dir)
    images_dir = base / "images"
    if not images_dir.is_dir():
        raise FileNotFoundError(f"session has no images folder: {images_dir}")
    meta = frame_meta or {}
    frames: list[dict[str, Any]] = []
    for path in sorted(images_dir.iterdir()):
        if not path.is_file() or path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        rel = path.relative_to(base).as_posix()
        entry: dict[str, Any] = {"image": rel, "sha256": sha256_file(path)}
        if rel in meta:
            for key, value in meta[rel].items():
                if key not in ("image", "sha256"):
                    entry[key] = value
        frames.append(entry)
    return {
        "kind": "capture_session",
        "session": base.name,
        "synthetic": False,
        "source": source,
        "video": video,
        "n_frames": len(frames),
        "frames": frames,
    }


def write_capture_manifest(session_dir: str | Path, manifest: dict[str, Any]) -> Path:
    target = Path(session_dir) / "manifest.json"
    target.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return target


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Capture sessions and frame manifests.")
    sub = parser.add_subparsers(dest="command", required=True)

    def add_common(subparser: argparse.ArgumentParser) -> None:
        subparser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
        subparser.add_argument("--session", required=True, help="Session folder name.")

    new_cmd = sub.add_parser("new-session", help="Create an empty session folder.")
    add_common(new_cmd)
    new_cmd.add_argument("--notes", default="")

    video_cmd = sub.add_parser("from-video", help="Extract frames from a video file.")
    add_common(video_cmd)
    video_cmd.add_argument("--video", required=True, type=Path)
    video_cmd.add_argument("--fps", type=float, default=2.0, help="Frames per second to keep.")
    video_cmd.add_argument("--max-side", type=int, default=1280)
    video_cmd.add_argument("--start-s", type=float, default=0.0)
    video_cmd.add_argument("--end-s", type=float, default=None)

    manifest_cmd = sub.add_parser("manifest", help="Rebuild manifest.json from images/.")
    add_common(manifest_cmd)
    manifest_cmd.add_argument("--source", default="")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.command == "new-session":
        session_dir = create_session(args.root, args.session, notes=args.notes)
        print(f"created session folder: {session_dir}")
        print(f"put frames in: {session_dir / 'images'}")
        return 0
    if args.command == "from-video":
        session_dir = create_session(args.root, args.session)
        entries = extract_video(
            args.video,
            session_dir,
            sample_fps=args.fps,
            max_side=args.max_side,
            start_s=args.start_s,
            end_s=args.end_s,
        )
        if not entries:
            print("no frames extracted: check the video path, fps and start/end times")
            return 1
        video_info = {
            "name": args.video.name,
            "sha256": sha256_file(args.video),
            "sample_fps": args.fps,
            "max_side": args.max_side,
        }
        meta = {entry["image"]: entry for entry in entries}
        manifest = build_capture_manifest(
            session_dir,
            source=f"video:{args.video.name}",
            video=video_info,
            frame_meta=meta,
        )
        target = write_capture_manifest(session_dir, manifest)
        print(f"extracted {len(entries)} frame(s) to {session_dir / 'images'}")
        print(f"wrote manifest: {target}")
        return 0
    if args.command == "manifest":
        session_dir = create_session(args.root, args.session)
        manifest = build_capture_manifest(session_dir, source=args.source)
        target = write_capture_manifest(session_dir, manifest)
        print(f"wrote manifest: {target} ({manifest['n_frames']} frame(s))")
        return 0
    raise ValueError(f"unknown command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
