"""Live Tier-1 run and deterministic replay of a recorded session.

Replay reads frames in sorted name order from ``<session>/images``. It writes
``alerts.jsonl`` and ``summary.json`` with no wall-clock fields, so two runs on
the same frames give byte-identical files. Measured FPS is printed to the
terminal and is not written into the deterministic summary.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sentinel.config import Config
from sentinel.detect.base import Detector
from sentinel.eval.manifest import sha256_file
from sentinel.live.console import ConsoleReporter
from sentinel.live.engine import FrameResult, Tier1Engine
from sentinel.live.render import annotate_frame, write_contact_sheet, write_frame_pngs, write_video
from sentinel.live.review import build_review_items, write_review_queue
from sentinel.schemas import Alert, InspectEvent
from sentinel.sources import FolderSource, build_source
from sentinel.track.tracker import IouTracker

REPLAY_SCHEMA_VERSION = 1


@dataclass(frozen=True)
class RunStats:
    frames: int
    tracks: int
    alerts: int
    elapsed_s: float
    fps: float
    out_dir: Path | None = None
    summary: dict[str, Any] | None = None
    review_queue: Path | None = None


def _make_detector(config: Config) -> Detector:
    from sentinel.detect import build_detector

    return build_detector(config)


def build_engine(
    config: Config,
    detector: Detector,
    alert_threshold: float | None = None,
    verify_queue: Any | None = None,
) -> Tier1Engine:
    tracker = IouTracker(
        iou_threshold=config.tracker.iou_threshold,
        max_age=config.tracker.max_age,
        duplicate_iou=config.tracker.duplicate_iou,
        center_gate=config.tracker.center_gate,
    )
    threshold = config.detector.conf_threshold if alert_threshold is None else alert_threshold
    if verify_queue is not None:
        return Tier1Engine(
            detector,
            alert_threshold=threshold,
            tracker=tracker,
            verify_queue=verify_queue,
            trigger_low=config.verify.trigger_low,
            trigger_high=config.verify.trigger_high,
            crop_max_side_px=config.verify.crop.max_side_px,
        )
    return Tier1Engine(detector, alert_threshold=threshold, tracker=tracker)


def _maybe_verify_queue(config: Config, verify_queue: Any | None) -> tuple[Any | None, bool]:
    """Return (queue, created_here). Builds a live queue only when verify.enabled."""
    if verify_queue is not None:
        return verify_queue, False
    if not config.verify.enabled:
        return None, False
    from sentinel.envcheck import load_env_file
    from sentinel.verify import build_verify_queue_from_config

    load_env_file(".env")
    queue, _info = build_verify_queue_from_config(config)
    return queue, queue is not None


def _write_verify_events(events: list[InspectEvent], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(event.model_dump(mode="json"), sort_keys=True) for event in events]
    path.write_text(("\n".join(lines) + "\n") if lines else "", encoding="utf-8")


def detector_meta(config: Config) -> dict[str, Any]:
    """Detector settings for reports, plus the weight file SHA-256 when present."""
    meta: dict[str, Any] = {
        "kind": config.detector.kind,
        "model": config.detector.model,
        "conf_threshold": config.detector.conf_threshold,
        "imgsz": config.live.imgsz,
        "classes": list(config.detector.classes),
        "prompts": dict(config.detector.prompts),
    }
    model = config.detector.model
    if model and Path(model).is_file():
        meta["weights_sha256"] = sha256_file(model)
    return meta


def _alert_dict(alert: Alert) -> dict[str, Any]:
    return alert.model_dump(mode="json")


def _write_alerts_jsonl(alerts: list[Alert], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(_alert_dict(alert), sort_keys=True) for alert in alerts]
    path.write_text(("\n".join(lines) + "\n") if lines else "", encoding="utf-8")


def _summary(
    config: Config, frames: int, tracks: int, alerts: list[Alert], kind: str
) -> dict[str, Any]:
    return {
        "schema_version": REPLAY_SCHEMA_VERSION,
        "kind": kind,
        "detector": detector_meta(config),
        "tracker": {
            "iou_threshold": config.tracker.iou_threshold,
            "max_age": config.tracker.max_age,
            "duplicate_iou": config.tracker.duplicate_iou,
            "center_gate": config.tracker.center_gate,
        },
        "live": {
            "stride": config.live.stride,
            "imgsz": config.live.imgsz,
            "max_queue": config.live.max_queue,
        },
        "alert_threshold": config.detector.conf_threshold,
        "n_frames": frames,
        "n_tracks": tracks,
        "n_alerts": len(alerts),
        "alerts": [_alert_dict(alert) for alert in alerts],
    }


def _run_frames(
    frames: Any,
    engine: Tier1Engine,
    *,
    annotate: bool,
    stride: int = 1,
    reporter: ConsoleReporter | None = None,
) -> tuple[int, list[Alert], list[Any], float]:
    if stride < 1:
        raise ValueError("stride must be >= 1")
    started = time.perf_counter()
    count = 0
    alerts: list[Alert] = []
    annotated: list[Any] = []
    for index, frame in enumerate(frames):
        if index % stride != 0:
            continue
        result: FrameResult = engine.process(frame)
        count += 1
        alerts.extend(result.alerts)
        if annotate:
            annotated.append(annotate_frame(frame.image, result))
        if reporter is not None:
            reporter.frame(result)
    elapsed = time.perf_counter() - started
    return count, alerts, annotated, elapsed


def run_replay(
    session_dir: str | Path,
    config: Config,
    out_dir: str | Path,
    *,
    detector: Detector | None = None,
    annotated_video: bool = True,
    annotated_dir: str | Path | None = None,
    contact_sheet: str | Path | None = None,
    video_fps: float = 10.0,
    note: str | None = None,
    verify_queue: Any | None = None,
    console_view: bool = False,
) -> RunStats:
    """Replay a recorded session folder deterministically.

    With no verifier queue the output files are byte-identical across runs.
    With verification enabled, ``verify_events.jsonl`` holds wall-clock latency
    fields and is not part of the deterministic summary.
    """
    session_path = Path(session_dir)
    images_dir = session_path / "images"
    if not images_dir.is_dir():
        raise FileNotFoundError(f"session has no images folder: {images_dir}")
    output = Path(out_dir)
    output.mkdir(parents=True, exist_ok=True)
    active_detector = detector if detector is not None else _make_detector(config)
    queue, created_queue = _maybe_verify_queue(config, verify_queue)
    engine = build_engine(config, active_detector, verify_queue=queue)
    source = FolderSource(images_dir, session=session_path.name)
    want_annotated = annotated_video or annotated_dir is not None or contact_sheet is not None
    reporter = ConsoleReporter() if console_view else None
    count, alerts, annotated, elapsed = _run_frames(
        source.frames(),
        engine,
        annotate=want_annotated,
        stride=config.live.stride,
        reporter=reporter,
    )
    if queue is not None:
        engine.drain_verify(timeout=config.verify.verdict_timeout_s)
        _write_verify_events(engine.verify_events, output / "verify_events.jsonl")
        if created_queue:
            queue.close()
    review_items = build_review_items(alerts, engine.verify_events)
    review_path = write_review_queue(review_items, output / "review_queue.jsonl")
    if reporter is not None:
        reporter.summary(engine.verify_events, review_items)
    summary = _summary(config, count, len(engine.tracker.history()), alerts, "live_tier1_replay")
    summary["session"] = session_path.name
    if note:
        summary["note"] = note
    _write_alerts_jsonl(alerts, output / "alerts.jsonl")
    _write_summary(summary, output / "summary.json")
    if annotated_video:
        if not annotated:
            raise ValueError(f"session has no frames to replay: {images_dir}")
        write_video(annotated, output / "annotated.mp4", fps=video_fps)
    if annotated_dir is not None:
        write_frame_pngs(annotated, annotated_dir)
    if contact_sheet is not None and annotated:
        write_contact_sheet(annotated, contact_sheet)
    fps = count / elapsed if elapsed > 0 else 0.0
    return RunStats(
        frames=count,
        tracks=len(engine.tracker.history()),
        alerts=len(alerts),
        elapsed_s=elapsed,
        fps=fps,
        out_dir=output,
        summary=summary,
        review_queue=review_path,
    )


def _write_summary(summary: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def run_live(
    config: Config,
    *,
    detector: Detector | None = None,
    out_video: str | Path | None = None,
    out_events: str | Path | None = None,
    out_summary: str | Path | None = None,
    annotated_dir: str | Path | None = None,
    contact_sheet: str | Path | None = None,
    show: bool = False,
    max_frames: int | None = None,
    verify_queue: Any | None = None,
    out_review: str | Path | None = None,
    console_view: bool = False,
) -> RunStats:
    """Run Tier 1 on the configured source (webcam, video or folder)."""
    active_detector = detector if detector is not None else _make_detector(config)
    queue, created_queue = _maybe_verify_queue(config, verify_queue)
    engine = build_engine(config, active_detector, verify_queue=queue)
    want_annotated = (
        show or out_video is not None or annotated_dir is not None or contact_sheet is not None
    )
    stride = config.live.stride
    started = time.perf_counter()
    count = 0
    alerts: list[Alert] = []
    annotated: list[Any] = []
    reporter = ConsoleReporter() if console_view else None
    cv2 = None
    if show:
        import cv2 as _cv2

        cv2 = _cv2
    with build_source(config) as source:
        for index, frame in enumerate(source.frames()):
            if max_frames is not None and count >= max_frames:
                break
            if index % stride != 0:
                continue
            result = engine.process(frame)
            count += 1
            alerts.extend(result.alerts)
            if want_annotated:
                rendered = annotate_frame(frame.image, result)
                annotated.append(rendered)
                if cv2 is not None:
                    cv2.imshow(
                        "Battery Sentinel - Tier 1", cv2.cvtColor(rendered, cv2.COLOR_RGB2BGR)
                    )
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), 27):
                        break
            if reporter is not None:
                reporter.frame(result)
    elapsed = time.perf_counter() - started
    if cv2 is not None:
        cv2.destroyAllWindows()
    if queue is not None:
        engine.drain_verify(timeout=config.verify.verdict_timeout_s)
        if out_events is not None:
            _write_verify_events(
                engine.verify_events, Path(out_events).with_name("verify_events.jsonl")
            )
        if created_queue:
            queue.close()
    review_items = build_review_items(alerts, engine.verify_events)
    review_path: Path | None = None
    if out_review is not None:
        review_path = write_review_queue(review_items, out_review)
    if reporter is not None:
        reporter.summary(engine.verify_events, review_items)
    summary = _summary(config, count, len(engine.tracker.history()), alerts, "live_tier1_run")
    summary["source"] = {"kind": config.source.kind, "session": config.source.session}
    if out_events is not None:
        _write_alerts_jsonl(alerts, Path(out_events))
    if out_summary is not None:
        _write_summary(summary, Path(out_summary))
    if out_video is not None and annotated:
        write_video(annotated, out_video, fps=10.0)
    if annotated_dir is not None:
        write_frame_pngs(annotated, annotated_dir)
    if contact_sheet is not None and annotated:
        write_contact_sheet(annotated, contact_sheet)
    fps = count / elapsed if elapsed > 0 else 0.0
    return RunStats(
        frames=count,
        tracks=len(engine.tracker.history()),
        alerts=len(alerts),
        elapsed_s=elapsed,
        fps=fps,
        out_dir=Path(out_video).parent if out_video is not None else None,
        summary=summary,
        review_queue=review_path,
    )
