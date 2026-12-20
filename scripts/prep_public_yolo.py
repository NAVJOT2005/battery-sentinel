"""Convert the public KITTI-style dataset (train/val/test) to YOLO format.

Dataset: "Object Detection: Batteries, Dice, and Toy Cars" by Mark Csizmadia
(Kaggle, markcsizmadia/object-detection-batteries-dices-and-toy-cars, CC0 1.0).

Mapping (recorded in docs/DATA.md):
- battery -> loose_battery (class 0)
- dice, toycar -> lookalike (class 2)
- candle, highlighter, spoon -> dropped (not part of the task classes)
- battery_device (class 1) has no public examples in this dataset.

Splits:
- Official train (1425 images) trains. It is split deterministically into
  ``images/train_fit`` (trains) and ``images/train_cal`` (internal calibration
  for early stopping). Both come from the official train split only.
- Official val and test are exported as ``images/val`` and ``images/test`` for
  reference. They are held out, never used for tuning, and are NOT in
  ``data.yaml``. Evaluation uses the committed manifest
  ``eval/manifests/public_external_v0.json`` (official val + test).

This is in-distribution public data used as an external proxy, not own capture.

Usage:
    python scripts/prep_public_yolo.py
    python scripts/prep_public_yolo.py --src data/external/battery_dice_toycars/dataset \
        --out data/yolo/public_battery --internal-val-frac 0.1 --seed 0
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from PIL import Image

DATASET_NAME = "public_external_battery_dice_toycars_v0"
CLASS_NAMES: tuple[str, ...] = ("loose_battery", "battery_device", "lookalike")
# Source KITTI class name -> YOLO class index. Dropped classes map to None.
CLASS_MAP: dict[str, int | None] = {
    "battery": 0,
    "dice": 2,
    "toycar": 2,
    "candle": None,
    "highlighter": None,
    "spoon": None,
}
MAPPING_NOTE = (
    "battery -> loose_battery (0); dice, toycar -> lookalike (2); "
    "candle, highlighter, spoon dropped; battery_device (1) has no public examples."
)
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png")


def parse_kitti_line(line: str) -> tuple[str, tuple[float, float, float, float]] | None:
    """Parse one KITTI line: class truncated occluded alpha xmin ymin xmax ymax ..."""
    parts = line.split()
    if not parts:
        return None
    source_class = parts[0]
    if source_class not in CLASS_MAP:
        raise ValueError(f"unknown KITTI class {source_class!r}")
    if len(parts) < 8:
        raise ValueError(f"unexpected label line: {line!r}")
    x1, y1, x2, y2 = (float(value) for value in parts[4:8])
    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"bad box in label line: {line!r}")
    return source_class, (x1, y1, x2, y2)


def to_yolo_line(
    class_index: int,
    box: tuple[float, float, float, float],
    width: int,
    height: int,
) -> str | None:
    """Convert a pixel box to a normalised YOLO line. Returns None if it clamps away."""
    if width < 1 or height < 1:
        raise ValueError("image width and height must be positive")
    x1 = min(max(0.0, box[0]), float(width))
    y1 = min(max(0.0, box[1]), float(height))
    x2 = min(max(0.0, box[2]), float(width))
    y2 = min(max(0.0, box[3]), float(height))
    if x2 <= x1 or y2 <= y1:
        return None
    cx = ((x1 + x2) / 2.0) / width
    cy = ((y1 + y2) / 2.0) / height
    bw = (x2 - x1) / width
    bh = (y2 - y1) / height
    return f"{class_index} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"


def convert_label_file(label_path: Path, width: int, height: int) -> tuple[list[str], Counter[str]]:
    """Convert one KITTI label file to YOLO lines. Returns (lines, source class counts)."""
    counts: Counter[str] = Counter()
    lines: list[str] = []
    for raw in label_path.read_text(encoding="utf-8").splitlines():
        parsed = parse_kitti_line(raw)
        if parsed is None:
            continue
        source_class, box = parsed
        counts[source_class] += 1
        class_index = CLASS_MAP[source_class]
        if class_index is None:
            continue
        line = to_yolo_line(class_index, box, width, height)
        if line is not None:
            lines.append(line)
    return lines, counts


def _find_image(images_dir: Path, stem: str) -> Path:
    for suffix in IMAGE_SUFFIXES:
        candidate = images_dir / f"{stem}{suffix}"
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"missing image for label stem {stem!r} in {images_dir}")


def _internal_split(stem: str, seed: int, frac: float) -> str:
    """Deterministic split of the official train split into fit and calibration."""
    digest = hashlib.sha256(f"{seed}:{stem}".encode()).digest()
    bucket = int.from_bytes(digest[:4], "big") % 10000
    return "cal" if bucket < int(round(frac * 10000)) else "fit"


def _convert_split(
    split_dir: Path,
    out_dir: Path,
    *,
    target_split: str,
    fit_stems: set[str] | None = None,
    cal_stems: set[str] | None = None,
) -> dict[str, object]:
    images_out = out_dir / "images" / target_split
    labels_out = out_dir / "labels" / target_split
    images_out.mkdir(parents=True, exist_ok=True)
    labels_out.mkdir(parents=True, exist_ok=True)
    images_dir = split_dir / "images"
    labels_dir = split_dir / "labels"
    class_counts: Counter[int] = Counter()
    dropped: Counter[str] = Counter()
    n_images = 0
    for label_path in sorted(labels_dir.glob("*.txt")):
        image_path = _find_image(images_dir, label_path.stem)
        with Image.open(image_path) as handle:
            width, height = handle.size
        lines, source_counts = convert_label_file(label_path, width, height)
        for source_class, count in source_counts.items():
            if CLASS_MAP[source_class] is None:
                dropped[source_class] += count
        for line in lines:
            class_counts[int(line.split()[0])] += 1
        targets = [(target_split, image_path, label_path, lines)]
        if fit_stems is not None and cal_stems is not None:
            if label_path.stem in fit_stems:
                targets.append(("train_fit", image_path, label_path, lines))
            elif label_path.stem in cal_stems:
                targets.append(("train_cal", image_path, label_path, lines))
        for split_name, src_image, src_label, yolo_lines in targets:
            dst_images = out_dir / "images" / split_name
            dst_labels = out_dir / "labels" / split_name
            dst_images.mkdir(parents=True, exist_ok=True)
            dst_labels.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_image, dst_images / src_image.name)
            text = ("\n".join(yolo_lines) + "\n") if yolo_lines else ""
            (dst_labels / f"{src_label.stem}.txt").write_text(text, encoding="utf-8")
        n_images += 1
    return {
        "images": n_images,
        "boxes_by_class": {
            CLASS_NAMES[index]: int(count) for index, count in sorted(class_counts.items())
        },
        "dropped_by_source_class": dict(sorted(dropped.items())),
    }


def write_data_yaml(
    out_dir: Path, *, train: str = "images/train_fit", val: str = "images/train_cal"
) -> Path:
    """Write the training YAML. Official val and test are held out and not listed."""
    path = out_dir / "data.yaml"
    lines = [
        "# Public external proxy dataset. Official val/test are held out and NOT listed here.",
        f"# Mapping: {MAPPING_NOTE}",
        f"# Internal split: train: {train}, val: {val} (both from the official train split).",
        f"path: {out_dir.resolve().as_posix()}",
        f"train: {train}",
        f"val: {val}",
        "names:",
    ]
    lines += [f"  {index}: {name}" for index, name in enumerate(CLASS_NAMES)]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def prepare_public_yolo(
    src_dir: str | Path,
    out_dir: str | Path,
    *,
    internal_val_frac: float = 0.1,
    seed: int = 0,
) -> dict[str, object]:
    """Convert train/val/test splits under ``src_dir`` into YOLO format under ``out_dir``."""
    if not 0.0 < internal_val_frac < 1.0:
        raise ValueError("internal_val_frac must be between 0 and 1")
    source = Path(src_dir)
    target = Path(out_dir)
    for split in ("train", "val", "test"):
        if not (source / split / "images").is_dir() or not (source / split / "labels").is_dir():
            raise FileNotFoundError(f"missing public split folders: {source / split}")
    train_labels = sorted((source / "train" / "labels").glob("*.txt"))
    if len(train_labels) < 2:
        raise ValueError("need at least two train label files for the internal split")
    fit_stems: set[str] = set()
    cal_stems: set[str] = set()
    for label_path in train_labels:
        split_name = _internal_split(label_path.stem, seed, internal_val_frac)
        (cal_stems if split_name == "cal" else fit_stems).add(label_path.stem)
    if not fit_stems or not cal_stems:
        raise ValueError("internal split produced an empty part; change internal_val_frac or seed")

    summary: dict[str, object] = {
        "dataset": DATASET_NAME,
        "source": source.as_posix(),
        "out": target.as_posix(),
        "class_names": list(CLASS_NAMES),
        "mapping": MAPPING_NOTE,
        "internal_val_frac": internal_val_frac,
        "seed": seed,
        "internal_split": {"train_fit": len(fit_stems), "train_cal": len(cal_stems)},
        "splits": {},
    }
    splits_summary: dict[str, object] = {}
    splits_summary["train"] = _convert_split(
        source / "train",
        target,
        target_split="train",
        fit_stems=fit_stems,
        cal_stems=cal_stems,
    )
    splits_summary["val"] = _convert_split(source / "val", target, target_split="val")
    splits_summary["test"] = _convert_split(source / "test", target, target_split="test")
    summary["splits"] = splits_summary
    yaml_path = write_data_yaml(target)
    summary["data_yaml"] = yaml_path.as_posix()
    (target / "prep_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--src",
        type=Path,
        default=Path("data/external/battery_dice_toycars/dataset"),
        help="Folder with train/val/test KITTI splits.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/yolo/public_battery"),
        help="YOLO output folder (gitignored under data/).",
    )
    parser.add_argument("--internal-val-frac", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    summary = prepare_public_yolo(
        args.src,
        args.out,
        internal_val_frac=args.internal_val_frac,
        seed=args.seed,
    )
    print(f"mapping: {summary['mapping']}")
    splits = summary["splits"]
    assert isinstance(splits, dict)
    for name in ("train", "val", "test"):
        info = splits[name]
        print(
            f"{name}: images={info['images']} boxes={info['boxes_by_class']} "
            f"dropped={info['dropped_by_source_class']}"
        )
    print(f"internal split: {summary['internal_split']}")
    print(f"data yaml: {summary['data_yaml']} (train=images/train_fit, val=images/train_cal)")
    print("Official val and test are held out and are not in data.yaml.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
