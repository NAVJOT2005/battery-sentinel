"""Tracker motion bench: synthetic moving items at measured processing FPS.

Reads the measured FPS from eval/reports/live_speed_v0.json (or --fps), then
runs the tracker on items crossing the frame at a belt speed with frame stride
1, 2 and 3. Reports ID switches, track fragmentation and alerts per true item
for the IoU-only tracker and for the tracker with velocity prediction and a
centre-distance gate.

Usage:
    python scripts/bench_tracker_motion.py \
        --speed-report eval/reports/live_speed_v0.json \
        --out eval/reports/tracker_motion_v0.json
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from sentinel.config import Config
from sentinel.track.motion import make_motion_scenario, run_motion_scenario
from sentinel.track.tracker import IouTracker


def _load_fps(speed_report: Path, override: float | None) -> list[dict[str, Any]]:
    if override is not None:
        return [{"label": "manual", "fps": override}]
    data = json.loads(speed_report.read_text(encoding="utf-8"))
    rows = []
    for row in data["results"]:
        rows.append({"label": f"imgsz_{row['imgsz']}", "fps": float(row["fps"])})
    if not rows:
        raise ValueError("speed report has no results")
    return rows


def run_bench(
    fps_rows: Sequence[dict[str, Any]],
    *,
    strides: Sequence[int] = (1, 2, 3),
    belt_speed_m_s: float = 0.15,
    config_path: Path = Path("configs/live_zeroshot.yaml"),
) -> dict[str, Any]:
    cfg = Config.load(config_path) if config_path.is_file() else Config()
    # A short max_age keeps stale fragmented tracks from stealing a later item.
    bench_max_age = 3
    scenarios: list[dict[str, Any]] = []
    for fps_row in fps_rows:
        for stride in strides:
            scenario = make_motion_scenario(
                fps=float(fps_row["fps"]),
                stride=int(stride),
                belt_speed_m_s=belt_speed_m_s,
            )
            before = run_motion_scenario(
                scenario,
                IouTracker(
                    iou_threshold=cfg.tracker.iou_threshold,
                    max_age=bench_max_age,
                    duplicate_iou=cfg.tracker.duplicate_iou,
                    center_gate=0.0,
                    use_velocity=False,
                ),
            )
            after = run_motion_scenario(
                scenario,
                IouTracker(
                    iou_threshold=cfg.tracker.iou_threshold,
                    max_age=bench_max_age,
                    duplicate_iou=cfg.tracker.duplicate_iou,
                    center_gate=cfg.tracker.center_gate,
                    use_velocity=True,
                ),
            )
            scenarios.append(
                {
                    "fps_label": fps_row["label"],
                    "fps": round(float(fps_row["fps"]), 3),
                    "stride": int(stride),
                    "n_frames": scenario.n_frames,
                    "step_px": round(scenario.step_px, 1),
                    "belt_speed_m_s": belt_speed_m_s,
                    "iou_only": before,
                    "velocity_and_gate": after,
                }
            )
    return {
        "schema_version": 1,
        "kind": "tracker_motion_bench_synthetic",
        "note": (
            "Synthetic moving items with a perfect detector. This isolates the "
            "tracker. It is not own-capture accuracy. Add the same metrics to a "
            "report when real phone video with ground truth exists."
        ),
        "tracker_config": {
            "iou_threshold": cfg.tracker.iou_threshold,
            "max_age": bench_max_age,
            "duplicate_iou": cfg.tracker.duplicate_iou,
            "center_gate": cfg.tracker.center_gate,
        },
        "scenarios": scenarios,
    }


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Synthetic tracker motion bench.")
    parser.add_argument(
        "--speed-report", type=Path, default=Path("eval/reports/live_speed_v0.json")
    )
    parser.add_argument("--fps", type=float, default=None)
    parser.add_argument("--belt-speed", type=float, default=0.15)
    parser.add_argument("--out", type=Path, default=Path("eval/reports/tracker_motion_v0.json"))
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    fps_rows = _load_fps(args.speed_report, args.fps)
    report = run_bench(fps_rows, belt_speed_m_s=args.belt_speed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for row in report["scenarios"]:
        before = row["iou_only"]["metrics"]
        after = row["velocity_and_gate"]["metrics"]
        print(
            f"{row['fps_label']} fps={row['fps']} stride={row['stride']}: "
            f"iou-only switches={before['id_switches']} fragments={before['extra_fragments']} "
            f"alerts/hazard={before['alerts_per_hazard_item']} | "
            f"velocity+gate switches={after['id_switches']} "
            f"fragments={after['extra_fragments']} "
            f"alerts/hazard={after['alerts_per_hazard_item']}"
        )
    print(f"report written: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
