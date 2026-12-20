"""Fetch the public external test set and build its hashed manifest.

Dataset: "Object Detection: Batteries, Dice, and Toy Cars" by Mark Csizmadia
(Kaggle, markcsizmadia/object-detection-batteries-dices-and-toy-cars, CC0 1.0).
It is used as an external test set only. No model is trained on it.

The archive holds KITTI-style text labels and official train/val/test splits.
The manifest uses the official val and test splits as two external test sessions:
battery boxes map to ``loose_battery`` (hazard); dice and toy cars map to
``lookalike`` (non-hazard). Near-duplicate frames are dropped with dhash both
within the held-out splits and against the official train split (train vs
val/test leakage check).

Usage:
    python scripts/fetch_public_eval.py             # download, extract, build manifest
    python scripts/fetch_public_eval.py --keep-zip  # keep the archive in data/external
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import tempfile
import threading
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from sentinel.eval.manifest import DatasetManifest
from sentinel.eval.splits import dedupe_hashes, dhash_file

DATASET_REF = "markcsizmadia/object-detection-batteries-dices-and-toy-cars"
DATASET_URL = (
    f"https://www.kaggle.com/api/v1/datasets/download/{DATASET_REF}?datasetVersionNumber=1"
)
EXTERNAL_DIR = Path("data/external")
ZIP_PATH = EXTERNAL_DIR / "batteries_dice_toycars.zip"
EXTRACT_DIR = EXTERNAL_DIR / "battery_dice_toycars"
DATA_DIR = EXTRACT_DIR / "dataset"
MANIFEST_PATH = Path("eval/manifests/public_external_v0.json")
DATASET_NAME = "public_external_battery_dice_toycars_v0"
DATASET_LICENSE = "CC0 1.0 Public Domain"
DATASET_SOURCE = (
    "Kaggle: markcsizmadia/object-detection-batteries-dices-and-toy-cars "
    "(M. A. Csizmadia, 2020, University of Manchester; CC0 1.0)"
)
SPLITS = ("val", "test")
CLASS_MAP = {
    "battery": "loose_battery",
    "dice": "lookalike",
    "toycar": "lookalike",
    "candle": "lookalike",
    "highlighter": "lookalike",
    "spoon": "lookalike",
}
MAX_HAMMING = 4
CHUNK_SIZE = 4 * 1024 * 1024


def _resolve_url(url: str) -> tuple[str, int]:
    """Follow redirects and return (final_url, content_length)."""
    request = urllib.request.Request(url, headers={"Range": "bytes=0-0"})
    with urllib.request.urlopen(request, timeout=60) as response:
        final_url = response.geturl()
        content_range = response.headers.get("Content-Range", "")
        if "/" in content_range:
            length = int(content_range.rsplit("/", 1)[1])
        else:
            length = int(response.headers.get("Content-Length", "0"))
    return final_url, length


def parallel_download(url: str, dest: Path, workers: int = 12) -> None:
    """Download ``url`` in parallel byte ranges, with a simple retry per chunk."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    final_url, length = _resolve_url(url)
    if length <= 0:
        raise RuntimeError("could not read content length for the dataset archive")
    parts_dir = Path(tempfile.mkdtemp(prefix="sentinel_dl_"))
    ranges: list[tuple[int, int, int]] = []
    for index, start in enumerate(range(0, length, CHUNK_SIZE)):
        end = min(start + CHUNK_SIZE - 1, length - 1)
        ranges.append((index, start, end))
    print(f"downloading {length / 1e6:.1f} MB in {len(ranges)} chunks...", flush=True)

    done = 0
    lock = threading.Lock()
    started = time.monotonic()

    def fetch(item: tuple[int, int, int]) -> None:
        nonlocal done
        index, start, end = item
        part_path = parts_dir / f"{index:05d}.part"
        expected = end - start + 1
        for attempt in range(5):
            try:
                request = urllib.request.Request(
                    final_url, headers={"Range": f"bytes={start}-{end}"}
                )
                with urllib.request.urlopen(request, timeout=180) as response:
                    data = response.read()
                if len(data) == expected:
                    part_path.write_bytes(data)
                    with lock:
                        done += 1
                        elapsed = max(time.monotonic() - started, 0.001)
                        print(
                            f"  chunk {done}/{len(ranges)} "
                            f"({done * CHUNK_SIZE / elapsed / 1e6:.2f} MB/s)",
                            flush=True,
                        )
                    return
            except OSError as exc:
                if attempt == 4:
                    raise RuntimeError(f"chunk {index} failed: {exc}") from exc
                time.sleep(2 * (attempt + 1))
        raise RuntimeError(f"chunk {index} returned the wrong size")

    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(fetch, ranges))
        tmp_dest = dest.with_suffix(dest.suffix + ".tmp")
        with tmp_dest.open("wb") as out:
            for index, _, _ in ranges:
                out.write((parts_dir / f"{index:05d}.part").read_bytes())
        tmp_dest.replace(dest)
    finally:
        shutil.rmtree(parts_dir, ignore_errors=True)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_kitti_labels(label_path: Path) -> list[tuple[str, tuple[float, float, float, float]]]:
    """Read KITTI-style lines: class truncated occluded alpha xmin ymin xmax ymax ..."""
    boxes: list[tuple[str, tuple[float, float, float, float]]] = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if not parts:
            continue
        if len(parts) < 8:
            raise ValueError(f"unexpected label line in {label_path}: {line!r}")
        source_class = parts[0]
        if source_class not in CLASS_MAP:
            raise ValueError(f"unknown class {source_class!r} in {label_path}")
        x1, y1, x2, y2 = (float(value) for value in parts[4:8])
        if x2 <= x1 or y2 <= y1:
            raise ValueError(f"bad box in {label_path}: {line!r}")
        boxes.append((CLASS_MAP[source_class], (x1, y1, x2, y2)))
    return boxes


def build_manifest() -> DatasetManifest:
    """Build the committed manifest from the official val and test splits."""
    frames = []
    hashes = []
    paths: list[Path] = []
    for split in SPLITS:
        session = f"public_{split}"
        for label_path in sorted((DATA_DIR / split / "labels").glob("*.txt")):
            image_path = DATA_DIR / split / "images" / f"{label_path.stem}.jpg"
            if not image_path.is_file():
                raise FileNotFoundError(f"missing image for label {label_path}")
            frames.append(
                {
                    "image": image_path.relative_to(EXTRACT_DIR).as_posix(),
                    "session": session,
                    "items": [
                        {
                            "item_id": f"{split}-{label_path.stem}-{index:02d}",
                            "cls": cls,
                            "box": [x1, y1, x2, y2],
                        }
                        for index, (cls, (x1, y1, x2, y2)) in enumerate(
                            parse_kitti_labels(label_path)
                        )
                    ],
                }
            )
            paths.append(image_path)
            hashes.append(dhash_file(image_path))
    kept, dropped = dedupe_hashes(hashes, max_hamming=MAX_HAMMING)
    train_hashes: list[int] = []
    train_dir = DATA_DIR / "train" / "images"
    if train_dir.is_dir():
        for image_path in sorted(train_dir.glob("*.jpg")):
            train_hashes.append(dhash_file(image_path))
    leaked: list[int] = []
    kept_after_leak: list[int] = []
    for index in kept:
        held_hash = hashes[index]
        if any((held_hash ^ train_hash).bit_count() <= MAX_HAMMING for train_hash in train_hashes):
            leaked.append(index)
            continue
        kept_after_leak.append(index)
    held_source_classes: dict[str, int] = {}
    for index in kept_after_leak:
        frame = frames[index]
        for split in SPLITS:
            if frame["session"] != f"public_{split}":
                continue
            label_path = DATA_DIR / split / "labels" / f"{Path(frame['image']).stem}.txt"
            for line in label_path.read_text(encoding="utf-8").splitlines():
                parts = line.split()
                if parts:
                    held_source_classes[parts[0]] = held_source_classes.get(parts[0], 0) + 1

    files: dict[str, str] = {}
    manifest_frames = []
    for index in kept_after_leak:
        frame = frames[index]
        files[frame["image"]] = sha256_file(EXTRACT_DIR / frame["image"])
        manifest_frames.append(frame)
    n_hazards = sum(
        1 for frame in manifest_frames for item in frame["items"] if item["cls"] == "loose_battery"
    )
    n_lookalikes = sum(
        1 for frame in manifest_frames for item in frame["items"] if item["cls"] == "lookalike"
    )
    manifest = DatasetManifest.model_validate(
        {
            "name": DATASET_NAME,
            "synthetic": False,
            "license": DATASET_LICENSE,
            "source": DATASET_SOURCE,
            "classes": ["loose_battery", "lookalike"],
            "files": files,
            "frames": manifest_frames,
            "notes": (
                "Public external test set (not used for training). Official val and test "
                "splits of the CC0 Kaggle dataset. Source classes: battery -> "
                "loose_battery; dice, toycar -> lookalike. "
                f"dhash near-duplicates dropped: {len(dropped)} within held-out and "
                f"{len(leaked)} matching train frames (max Hamming {MAX_HAMMING}). "
                f"Held-out source boxes after drops: {held_source_classes}. "
                "No held-out candle, highlighter or spoon boxes are present. "
                "Lookalikes are dice and toy cars only: easy negatives, in-distribution. "
                "External proxy only: this is not own-capture data."
            ),
        }
    )
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps(manifest.model_dump(), indent=2) + "\n", encoding="utf-8")
    print(
        f"manifest: {MANIFEST_PATH} | frames={len(manifest_frames)} "
        f"dropped_duplicates={len(dropped)} dropped_train_matches={len(leaked)} "
        f"hazards={n_hazards} lookalikes={n_lookalikes} "
        f"held_source_boxes={held_source_classes}",
        flush=True,
    )
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--keep-zip", action="store_true")
    parser.add_argument("--skip-manifest", action="store_true")
    parser.add_argument("--manifest-only", action="store_true")
    args = parser.parse_args()

    if not args.manifest_only:
        if not ZIP_PATH.exists() or ZIP_PATH.stat().st_size == 0:
            parallel_download(DATASET_URL, ZIP_PATH)
        else:
            print(f"archive already present: {ZIP_PATH}", flush=True)
        if not DATA_DIR.exists():
            EXTRACT_DIR.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(ZIP_PATH) as archive:
                archive.extractall(EXTRACT_DIR)
            print(f"extracted to {EXTRACT_DIR}", flush=True)
        if not args.keep_zip:
            ZIP_PATH.unlink(missing_ok=True)

    if not args.skip_manifest:
        build_manifest()
    return 0


if __name__ == "__main__":
    sys.exit(main())
