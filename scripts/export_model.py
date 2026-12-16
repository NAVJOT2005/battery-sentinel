"""Export trained weights for CPU inference (ONNX or OpenVINO) and record the hash.

The laptop has a 4 GB GTX 1650. Do not install the CUDA torch wheel. Run CPU
inference with the nano model. If measured FPS is too low, export to ONNX and
measure FPS again; report the measured number.

On Colab or Kaggle, export after training, then download the exported file and
the SHA-256 sidecar JSON. Keep weights out of git.

Usage:
    python scripts/export_model.py --weights data/weights/baseline_nano.pt \\
        --format onnx --imgsz 640 --copy-to data/weights/baseline_nano.onnx
"""

from __future__ import annotations

import argparse
import shutil
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from train import sha256_file


def _default_exporter(weights: Path, fmt: str, imgsz: int) -> str:
    from ultralytics import YOLO

    exported = YOLO(str(weights)).export(format=fmt, imgsz=imgsz, dynamic=False)
    return str(exported)


def export_weights(
    weights: str | Path,
    fmt: str = "onnx",
    imgsz: int = 640,
    copy_to: str | Path | None = None,
    exporter: Callable[[Path, str, int], str] | None = None,
) -> dict[str, Any]:
    """Export weights, optionally copy the result, and return a SHA-256 record."""
    if fmt not in ("onnx", "openvino"):
        raise ValueError(f"unsupported export format: {fmt!r} (use onnx or openvino)")
    source = Path(weights)
    if not source.is_file():
        raise FileNotFoundError(f"weights not found: {source}")
    run_export = exporter or _default_exporter
    exported = Path(run_export(source, fmt, imgsz))
    if not exported.exists():
        raise FileNotFoundError(f"export did not create {exported}")
    target = Path(copy_to) if copy_to is not None else exported
    if target.resolve() != exported.resolve():
        target.parent.mkdir(parents=True, exist_ok=True)
        if exported.is_dir():
            if target.exists():
                shutil.rmtree(target)
            shutil.copytree(exported, target)
        else:
            shutil.copy2(exported, target)
    digest = sha256_file(target) if target.is_file() else None
    meta: dict[str, Any] = {
        "source_weights": source.as_posix(),
        "format": fmt,
        "exported": target.as_posix(),
        "is_dir": target.is_dir(),
        "sha256": digest,
    }
    sidecar = target.with_name(target.name + ".json")
    import json

    sidecar.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--weights", required=True, type=Path, help="Path to best.pt")
    parser.add_argument("--format", choices=("onnx", "openvino"), default="onnx")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument(
        "--copy-to",
        type=Path,
        default=None,
        help="Stable local path for the export (for example data/weights/baseline_nano.onnx).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    meta = export_weights(args.weights, fmt=args.format, imgsz=args.imgsz, copy_to=args.copy_to)
    print(f"exported: {meta['exported']}")
    print(f"sha256: {meta['sha256']}")
    print("Download it from the Colab/Kaggle file browser. Keep weights out of git.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
