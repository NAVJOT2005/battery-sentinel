"""Measure CPU FPS and per-frame latency for the live detector at two sizes.

Usage (vision env):
    python scripts/bench_live_speed.py --config configs/live_zeroshot.yaml \
        --images data/sessions/public_demo/images --out eval/reports/live_speed_v0.json

The report names the model and weight hash. It is a speed measurement only.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from sentinel.config import Config
from sentinel.detect import build_detector
from sentinel.eval.manifest import sha256_file

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def percentile(values: Sequence[float], q: float) -> float:
    """Nearest-rank percentile. Deterministic and simple."""
    if not values:
        raise ValueError("no values")
    ordered = sorted(values)
    rank = max(1, math.ceil(q * len(ordered)))
    return ordered[min(rank, len(ordered)) - 1]


def _image_paths(images_dir: Path, limit: int) -> list[Path]:
    paths = sorted(
        path
        for path in images_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )
    if not paths:
        raise FileNotFoundError(f"no images in {images_dir}")
    return paths[:limit]


def bench_speed(
    config_path: Path,
    images_dir: Path,
    sizes: Sequence[int],
    limit: int = 12,
) -> dict[str, Any]:
    cfg = Config.load(config_path)
    paths = _image_paths(images_dir, limit)
    images = []
    for path in paths:
        with Image.open(path) as handle:
            images.append(np.asarray(handle.convert("RGB")))
    model_label = cfg.detector.model or "unset"
    weights_sha = (
        sha256_file(cfg.detector.model)
        if cfg.detector.model and Path(cfg.detector.model).is_file()
        else None
    )
    results: list[dict[str, Any]] = []
    for size in sizes:
        cfg.live.imgsz = int(size)
        detector = build_detector(cfg)
        load_started = time.perf_counter()
        detector.load()  # type: ignore[attr-defined]
        load_s = time.perf_counter() - load_started
        latencies_ms: list[float] = []
        detections = 0
        started = time.perf_counter()
        for index, image in enumerate(images):
            frame_started = time.perf_counter()
            found = detector.predict(image, frame_id=index)
            latencies_ms.append((time.perf_counter() - frame_started) * 1000.0)
            detections += len(found)
        elapsed = time.perf_counter() - started
        detector.close()
        results.append(
            {
                "imgsz": int(size),
                "n_frames": len(images),
                "load_s": round(load_s, 3),
                "elapsed_s": round(elapsed, 3),
                "fps": round(len(images) / elapsed, 3) if elapsed > 0 else None,
                "latency_ms_p50": round(percentile(latencies_ms, 0.50), 1),
                "latency_ms_p95": round(percentile(latencies_ms, 0.95), 1),
                "latency_ms_mean": round(sum(latencies_ms) / len(latencies_ms), 1),
                "detections": detections,
            }
        )
    return {
        "schema_version": 1,
        "kind": "live_speed_bench",
        "model": model_label,
        "detector_kind": cfg.detector.kind,
        "weights_sha256": weights_sha,
        "conf_threshold": cfg.detector.conf_threshold,
        "device": "cpu",
        "image_source": images_dir.as_posix(),
        "note": (
            "Speed only. No accuracy claim. Measured on this CPU with CPU torch. "
            "The zero-shot YOLO-World model is a placeholder, not trained weights."
        ),
        "results": results,
    }


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Measure live detector FPS and latency.")
    parser.add_argument("--config", type=Path, default=Path("configs/live_zeroshot.yaml"))
    parser.add_argument("--images", type=Path, default=Path("data/sessions/public_demo/images"))
    parser.add_argument("--sizes", type=int, nargs="+", default=[640, 320])
    parser.add_argument("--limit", type=int, default=12)
    parser.add_argument("--out", type=Path, default=Path("eval/reports/live_speed_v0.json"))
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    report = bench_speed(args.config, args.images, args.sizes, limit=args.limit)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for row in report["results"]:
        print(
            f"imgsz {row['imgsz']}: {row['fps']} FPS, "
            f"p50 {row['latency_ms_p50']} ms, p95 {row['latency_ms_p95']} ms"
        )
    print(f"report written: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
