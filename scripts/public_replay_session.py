"""Build a replay session folder from public battery photos in the eval manifest.

The demo needs visible alerts. The synthetic smoke frames raise none with the
zero-shot placeholder, so this script copies real battery photos from the
public dataset into ``<out>/images`` for ``sentinel live replay``.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path


def select_battery_frames(manifest: dict, limit: int) -> list[dict]:
    """Return up to ``limit`` frames that contain at least one loose_battery box."""
    picked: list[dict] = []
    for frame in manifest.get("frames", []):
        if any(item.get("cls") == "loose_battery" for item in frame.get("items", [])):
            picked.append(frame)
        if len(picked) >= limit:
            break
    return picked


def build_session(
    manifest_path: str | Path,
    data_root: str | Path,
    out_dir: str | Path,
    *,
    limit: int = 12,
) -> list[Path]:
    """Copy selected public images into ``out_dir/images``; return their paths."""
    if limit < 1:
        raise ValueError("limit must be >= 1")
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    picked = select_battery_frames(manifest, limit)
    if not picked:
        raise ValueError("no frames with loose_battery items in the manifest")
    images = Path(out_dir) / "images"
    images.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for index, frame in enumerate(picked):
        source = Path(data_root) / frame["image"]
        if not source.is_file():
            raise FileNotFoundError(f"missing source image: {source}")
        target = images / f"{index:03d}_{source.stem}{source.suffix}"
        shutil.copyfile(source, target)
        written.append(target)
    meta = {
        "source_manifest": Path(manifest_path).as_posix(),
        "frames": [frame["image"] for frame in picked],
    }
    (Path(out_dir) / "session.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default="eval/manifests/public_external_v0.json")
    parser.add_argument("--data-root", default="data/external/battery_dice_toycars")
    parser.add_argument("--out", default="runs/public_battery_session")
    parser.add_argument("--limit", type=int, default=12)
    args = parser.parse_args(argv)
    try:
        written = build_session(args.manifest, args.data_root, args.out, limit=args.limit)
    except (FileNotFoundError, ValueError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"wrote {len(written)} image(s) to {Path(args.out) / 'images'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
