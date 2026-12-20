"""Train the baseline detector on a GPU machine (Colab or Kaggle).

Do not train on the 4 GB laptop GPU. Train on Colab or Kaggle, download the
weights, and keep them in ``data/weights/`` (gitignored). Record the SHA-256 of
every weight file in the evaluation report.

Build the YOLO dataset with ``scripts/prep_public_yolo.py`` (public external
proxy: official train split only; official val/test stay held out)::

    data/yolo/public_battery/
      data.yaml              # path, train: images/train_fit, val: images/train_cal, names
      images/train_fit/      # official train split (trains)
      images/train_cal/      # internal calibration, official train split
      labels/train_fit/
      labels/train_cal/

Usage:
    python scripts/train.py --data data/yolo/public_battery/data.yaml \\
        --model yolo11n.pt --epochs 100 --imgsz 640 --batch 16 --device 0 \\
        --name baseline_nano --copy-to data/weights/baseline_nano.pt
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

DEFAULT_CLASSES: tuple[str, ...] = ("loose_battery", "battery_device", "lookalike")


def sha256_file(path: str | Path) -> str:
    """SHA-256 hex digest of a file, read in chunks."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_data_yaml(
    root: str | Path,
    out: str | Path,
    classes: Sequence[str] = DEFAULT_CLASSES,
    train: str = "images/train",
    val: str = "images/val",
) -> Path:
    """Write a YOLO data.yaml that points at ``root`` and check its folders exist."""
    base = Path(root).resolve()
    for split in (train, val):
        image_dir = base / split
        label_dir = base / split.replace("images", "labels", 1)
        if not image_dir.is_dir():
            raise FileNotFoundError(f"missing YOLO image folder: {image_dir}")
        if not label_dir.is_dir():
            raise FileNotFoundError(f"missing YOLO label folder: {label_dir}")
    lines = [
        f"path: {base.as_posix()}",
        f"train: {train}",
        f"val: {val}",
        "names:",
    ]
    lines += [f"  {index}: {name}" for index, name in enumerate(classes)]
    target = Path(out)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return target


def train_yolo(
    data_yaml: str | Path,
    model: str = "yolo11n.pt",
    *,
    epochs: int = 100,
    imgsz: int = 640,
    batch: int = 16,
    device: str = "0",
    project: str = "runs/train",
    name: str = "baseline_nano",
    patience: int = 30,
    workers: int = 8,
    trainer: Callable[..., Any] | None = None,
) -> Path:
    """Train with Ultralytics and return the run folder (contains weights/best.pt)."""
    if trainer is None:

        def _default_trainer(model_arg: str, **kwargs: Any) -> Any:
            from ultralytics import YOLO

            return YOLO(model_arg).train(**kwargs)

        trainer = _default_trainer
    result = trainer(
        model,
        data=str(data_yaml),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        project=project,
        name=name,
        patience=patience,
        workers=workers,
        exist_ok=True,
    )
    save_dir = getattr(result, "save_dir", None)
    if save_dir is None and hasattr(result, "trainer"):
        save_dir = getattr(result.trainer, "save_dir", None)
    if save_dir is None:
        save_dir = Path(project) / name
    return Path(save_dir)


def publish_weights(best_weights: str | Path, copy_to: str | Path) -> dict[str, Any]:
    """Copy trained weights to a stable path and write a SHA-256 sidecar JSON."""
    source = Path(best_weights)
    if not source.is_file():
        raise FileNotFoundError(f"weights not found: {source}")
    target = Path(copy_to)
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)
    digest = sha256_file(target)
    sidecar = target.with_suffix(target.suffix + ".json")
    meta = {
        "weights": target.as_posix(),
        "sha256": digest,
        "bytes": target.stat().st_size,
    }
    sidecar.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", required=True, type=Path, help="YOLO data.yaml")
    parser.add_argument("--model", default="yolo11n.pt", help="Ultralytics model name or path")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="0", help="'0' for GPU 0, 'cpu' for CPU")
    parser.add_argument("--project", default="runs/train")
    parser.add_argument("--name", default="baseline_nano")
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--copy-to",
        type=Path,
        default=Path("data/weights/baseline_nano.pt"),
        help="Stable local path for best.pt (gitignored).",
    )
    parser.add_argument("--no-copy", action="store_true", help="Do not copy best.pt")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    if not args.data.is_file():
        raise SystemExit(f"data yaml not found: {args.data}")
    save_dir = train_yolo(
        args.data,
        args.model,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=args.project,
        name=args.name,
        patience=args.patience,
        workers=args.workers,
    )
    best = save_dir / "weights" / "best.pt"
    print(f"run folder: {save_dir}")
    print(f"best weights: {best} (exists={best.is_file()})")
    if not args.no_copy and best.is_file():
        meta = publish_weights(best, args.copy_to)
        print(f"copied weights to {meta['weights']}")
        print(f"sha256: {meta['sha256']}")
        print("Do not commit weights. Record the sha256 in the evaluation report.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
