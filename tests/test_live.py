from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from sentinel.config import Config
from sentinel.detect.base import Detector
from sentinel.live import FrameResult, Tier1Engine, annotate_frame, run_replay
from sentinel.live.render import write_contact_sheet
from sentinel.schemas import BBox, Detection, ItemType
from sentinel.sources.base import Frame
from sentinel.track import IouTracker
from sentinel.track.motion import make_motion_scenario, run_motion_scenario

CLASSES = ("loose_battery", "battery_device", "lookalike")
HAZARD_BOX = (2.0, 2.0, 14.0, 14.0)
LOOKALIKE_BOX = (18.0, 2.0, 30.0, 14.0)


def _det(
    cls: ItemType,
    score: float,
    box: tuple[float, float, float, float],
    frame_id: int = 0,
) -> Detection:
    return Detection(
        class_name=cls,
        score=score,
        bbox=BBox(x1=box[0], y1=box[1], x2=box[2], y2=box[3]),
        frame_id=frame_id,
    )


class _ScriptedDetector(Detector):
    classes = CLASSES

    def __init__(
        self,
        items: dict[int, list[tuple[ItemType, float, tuple[float, float, float, float]]]],
    ) -> None:
        self.items = items

    def predict(self, image: np.ndarray, frame_id: int = 0) -> list[Detection]:
        return [
            _det(cls, score, box, frame_id=frame_id)
            for cls, score, box in self.items.get(frame_id, [])
        ]


def _frame(frame_id: int, width: int = 32, height: int = 24) -> Frame:
    image = np.zeros((height, width, 3), dtype=np.uint8)
    image[2:14, 2:14] = 200
    return Frame(
        frame_id=frame_id,
        timestamp=float(frame_id),
        session="s1",
        image=image,
        path=None,
    )


# --- tracker ---------------------------------------------------------------


def test_tracker_keeps_id_across_frames_and_suppresses_duplicates() -> None:
    tracker = IouTracker(iou_threshold=0.3, max_age=2, duplicate_iou=0.7)
    # Same box twice with different classes: one detection survives, higher score wins.
    tracks = tracker.update(
        [
            _det(ItemType.LOOSE_BATTERY, 0.8, HAZARD_BOX),
            _det(ItemType.BATTERY_DEVICE, 0.6, HAZARD_BOX),
        ],
        0,
    )
    assert len(tracks) == 1
    assert tracks[0].track_id == 0
    assert tracks[0].class_name == ItemType.LOOSE_BATTERY
    assert tracks[0].best_score == pytest.approx(0.8)
    assert tracks[0].frames_seen == 1

    tracks = tracker.update([_det(ItemType.LOOSE_BATTERY, 0.9, (3.0, 2.0, 15.0, 14.0))], 1)
    assert [track.track_id for track in tracks] == [0]
    assert tracks[0].best_score == pytest.approx(0.9)
    assert tracks[0].frames_seen == 2
    assert tracks[0].first_frame == 0 and tracks[0].last_frame == 1

    assert len(tracker.update([], 2)) == 1
    assert tracker.update([], 4) == []
    tracks = tracker.update([_det(ItemType.LOOSE_BATTERY, 0.7, HAZARD_BOX)], 5)
    assert [track.track_id for track in tracks] == [1]
    assert [track.track_id for track in tracker.history()] == [0, 1]


def test_tracker_new_item_gets_new_id_and_old_track_expires() -> None:
    tracker = IouTracker(iou_threshold=0.3, max_age=0, duplicate_iou=0.7)
    tracks = tracker.update(
        [
            _det(ItemType.LOOSE_BATTERY, 0.8, HAZARD_BOX),
            _det(ItemType.LOOKALIKE, 0.7, LOOKALIKE_BOX),
        ],
        0,
    )
    assert [track.track_id for track in tracks] == [0, 1]
    tracks = tracker.update([_det(ItemType.LOOSE_BATTERY, 0.8, HAZARD_BOX)], 1)
    # max_age=0 drops the unmatched lookalike at the next frame.
    assert [track.track_id for track in tracks] == [0]
    assert [track.track_id for track in tracker.history()] == [0, 1]


def test_tracker_rejects_bad_parameters() -> None:
    with pytest.raises(ValueError):
        IouTracker(iou_threshold=0.0)
    with pytest.raises(ValueError):
        IouTracker(max_age=-1)
    with pytest.raises(ValueError):
        IouTracker(duplicate_iou=1.5)


# --- engine ----------------------------------------------------------------


def test_engine_raises_one_alert_per_track() -> None:
    detector = _ScriptedDetector(
        {index: [(ItemType.LOOSE_BATTERY, 0.9, HAZARD_BOX)] for index in range(5)}
    )
    detector.items[2].append((ItemType.LOOKALIKE, 0.95, LOOKALIKE_BOX))
    engine = Tier1Engine(detector, alert_threshold=0.5, tracker=IouTracker())
    alerts = []
    for frame_id in range(5):
        result = engine.process(_frame(frame_id))
        alerts.extend(result.alerts)
    assert len(alerts) == 1
    alert = alerts[0]
    assert alert.alert_id == 0
    assert alert.track_id == 0
    assert alert.frame_id == 0
    assert alert.timestamp == pytest.approx(0.0)
    assert alert.class_name == ItemType.LOOSE_BATTERY
    assert alert.score == pytest.approx(0.9)
    assert engine.summary(5) == {"frames": 5, "tracks": 2, "alerts": 1}


def test_engine_waits_for_threshold_then_alerts_once() -> None:
    detector = _ScriptedDetector(
        {
            0: [(ItemType.LOOSE_BATTERY, 0.4, HAZARD_BOX)],
            1: [(ItemType.LOOSE_BATTERY, 0.55, HAZARD_BOX)],
            2: [(ItemType.LOOSE_BATTERY, 0.99, HAZARD_BOX)],
        }
    )
    engine = Tier1Engine(detector, alert_threshold=0.5, tracker=IouTracker())
    assert engine.process(_frame(0)).alerts == ()
    second = engine.process(_frame(1))
    assert len(second.alerts) == 1
    assert second.alerts[0].frame_id == 1
    assert second.alerts[0].score == pytest.approx(0.55)
    assert engine.process(_frame(2)).alerts == ()
    assert len(engine.alerts) == 1


def test_engine_does_not_alert_for_lookalike() -> None:
    detector = _ScriptedDetector(
        {index: [(ItemType.LOOKALIKE, 0.99, LOOKALIKE_BOX)] for index in range(3)}
    )
    engine = Tier1Engine(detector, alert_threshold=0.5)
    for frame_id in range(3):
        assert engine.process(_frame(frame_id)).alerts == ()
    assert engine.alerts == []


def test_engine_rejects_bad_threshold() -> None:
    with pytest.raises(ValueError, match="alert_threshold"):
        Tier1Engine(_ScriptedDetector({}), alert_threshold=1.5)


# --- render and replay -----------------------------------------------------


def test_annotate_frame_is_deterministic_and_keeps_shape() -> None:
    detector = _ScriptedDetector({0: [(ItemType.LOOSE_BATTERY, 0.9, HAZARD_BOX)]})
    engine = Tier1Engine(detector, alert_threshold=0.5)
    frame = _frame(0)
    result = engine.process(frame)
    first = annotate_frame(frame.image, result)
    second = annotate_frame(frame.image, result)
    assert first.shape == frame.image.shape
    assert np.array_equal(first, second)
    assert not np.array_equal(first, frame.image)
    assert isinstance(result, FrameResult)


def _make_session(tmp_path: Path, frames: int = 5) -> Path:
    session_dir = tmp_path / "session_a"
    images_dir = session_dir / "images"
    images_dir.mkdir(parents=True)
    for index in range(frames):
        Image.new("RGB", (32, 24), (30 + index, 40, 50)).save(images_dir / f"frame_{index:06d}.png")
    return session_dir


def test_replay_is_deterministic_and_one_alert_per_item(tmp_path: Path) -> None:
    session_dir = _make_session(tmp_path)
    detector = _ScriptedDetector(
        {
            index: [
                (ItemType.LOOSE_BATTERY, 0.9, HAZARD_BOX),
                (ItemType.LOOKALIKE, 0.4, LOOKALIKE_BOX),
            ]
            for index in range(5)
        }
    )
    config = Config.model_validate({"detector": {"conf_threshold": 0.5}})
    out_one = tmp_path / "out1"
    out_two = tmp_path / "out2"
    stats_one = run_replay(
        session_dir,
        config,
        out_one,
        detector=detector,
        annotated_video=False,
        annotated_dir=out_one / "frames",
    )
    stats_two = run_replay(
        session_dir,
        config,
        out_two,
        detector=detector,
        annotated_video=False,
    )
    assert stats_one.frames == 5
    assert stats_one.alerts == 1
    assert stats_one.tracks == 2
    assert (out_one / "alerts.jsonl").read_bytes() == (out_two / "alerts.jsonl").read_bytes()
    assert (out_one / "summary.json").read_bytes() == (out_two / "summary.json").read_bytes()
    lines = (out_one / "alerts.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    alert = json.loads(lines[0])
    assert alert["track_id"] == 0
    assert alert["frame_id"] == 0
    assert alert["class_name"] == "loose_battery"
    assert alert["score"] == pytest.approx(0.9)
    summary = json.loads((out_one / "summary.json").read_text(encoding="utf-8"))
    assert summary["kind"] == "live_tier1_replay"
    assert summary["n_frames"] == 5
    assert summary["n_tracks"] == 2
    assert summary["n_alerts"] == 1
    assert summary["session"] == "session_a"
    assert summary["detector"]["classes"] == list(CLASSES)
    assert len(list((out_one / "frames").glob("*.png"))) == 5
    assert stats_two.frames == 5


def test_replay_rejects_session_without_images(tmp_path: Path) -> None:
    config = Config.model_validate({"detector": {"conf_threshold": 0.5}})
    with pytest.raises(FileNotFoundError, match="images"):
        run_replay(tmp_path, config, tmp_path / "out", detector=_ScriptedDetector({}))


def test_replay_stride_skips_frames(tmp_path: Path) -> None:
    session_dir = _make_session(tmp_path, frames=5)
    detector = _ScriptedDetector({})
    config = Config.model_validate({"live": {"stride": 2}})
    stats = run_replay(
        session_dir, config, tmp_path / "out", detector=detector, annotated_video=False
    )
    assert stats.frames == 3


def test_contact_sheet_writes_one_png(tmp_path: Path) -> None:
    frames = [np.full((24, 32, 3), 10 * index, dtype=np.uint8) for index in range(5)]
    out = write_contact_sheet(frames, tmp_path / "sheet.png", cols=3, thumb_width=64)
    assert out.is_file()
    with Image.open(out) as image:
        width, height = image.size
    # 3 columns x 2 rows, 4 px gaps, 64 px thumbs at 4:3 ratio (48 px high)
    assert width == 3 * 64 + 4 * 4
    assert height == 2 * 48 + 3 * 4
    with pytest.raises(ValueError):
        write_contact_sheet([], tmp_path / "empty.png")


def test_replay_writes_contact_sheet(tmp_path: Path) -> None:
    session_dir = _make_session(tmp_path, frames=4)
    detector = _ScriptedDetector({0: [(ItemType.LOOSE_BATTERY, 0.9, HAZARD_BOX)]})
    config = Config.model_validate({"detector": {"conf_threshold": 0.5}})
    out = tmp_path / "out"
    run_replay(
        session_dir,
        config,
        out,
        detector=detector,
        annotated_video=False,
        contact_sheet=out / "contact_sheet.png",
    )
    assert (out / "contact_sheet.png").is_file()
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["live"]["stride"] == 1
    assert summary["tracker"]["center_gate"] == pytest.approx(3.0)


# --- tracker motion bench --------------------------------------------------


def test_tracker_motion_velocity_gate_keeps_ids() -> None:
    # 1 FPS processing (measured YOLO-World speed) with frame stride 1, 2 and 3.
    for stride in (1, 2):
        scenario = make_motion_scenario(fps=1.0, stride=stride, belt_speed_m_s=0.15)
        result = run_motion_scenario(
            scenario,
            IouTracker(iou_threshold=0.3, max_age=3, duplicate_iou=0.7, center_gate=3.0),
        )
        metrics = result["metrics"]
        assert metrics["id_switches"] == 0
        assert metrics["extra_fragments"] == 0
        assert metrics["alerts_per_hazard_item"] == pytest.approx(1.0)
        assert metrics["false_alerts_on_non_hazard"] == 0


def test_tracker_motion_iou_only_fragments_at_measured_fps() -> None:
    scenario = make_motion_scenario(fps=1.0, stride=1, belt_speed_m_s=0.15)
    result = run_motion_scenario(
        scenario,
        IouTracker(iou_threshold=0.3, max_age=3, duplicate_iou=0.7, center_gate=0.0),
    )
    metrics = result["metrics"]
    assert metrics["id_switches"] > 0
    assert metrics["extra_fragments"] > 0
    assert metrics["alerts_per_hazard_item"] > 1.0


def test_tracker_motion_3fps_all_strides_keep_ids() -> None:
    for stride in (1, 2, 3):
        scenario = make_motion_scenario(fps=3.0, stride=stride, belt_speed_m_s=0.15)
        result = run_motion_scenario(
            scenario,
            IouTracker(iou_threshold=0.3, max_age=3, duplicate_iou=0.7, center_gate=3.0),
        )
        metrics = result["metrics"]
        assert metrics["id_switches"] == 0
        assert metrics["alerts_per_hazard_item"] == pytest.approx(1.0)
