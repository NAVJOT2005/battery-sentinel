from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import capture  # noqa: E402
import export_model  # noqa: E402
import prelabel  # noqa: E402
import prep_public_yolo  # noqa: E402
import public_replay_session  # noqa: E402
import train  # noqa: E402

from sentinel.detect.base import Detector  # noqa: E402
from sentinel.schemas import BBox, Detection, ItemType  # noqa: E402

CLASSES = ("loose_battery", "battery_device", "lookalike")


# --- train / export --------------------------------------------------------


def test_sha256_file(tmp_path: Path) -> None:
    path = tmp_path / "x.bin"
    path.write_bytes(b"battery")
    assert train.sha256_file(path) == hashlib.sha256(b"battery").hexdigest()


def test_write_data_yaml_checks_folders(tmp_path: Path) -> None:
    root = tmp_path / "yolo"
    with pytest.raises(FileNotFoundError, match="image folder"):
        train.write_data_yaml(root, tmp_path / "data.yaml")
    for split in ("train", "val"):
        (root / "images" / split).mkdir(parents=True)
        (root / "labels" / split).mkdir(parents=True)
    out = train.write_data_yaml(root, tmp_path / "data.yaml")
    text = out.read_text(encoding="utf-8")
    assert "train: images/train" in text
    assert "  0: loose_battery" in text
    assert "  1: battery_device" in text
    assert "  2: lookalike" in text


def test_train_yolo_passes_options_and_returns_save_dir(tmp_path: Path) -> None:
    seen: dict[str, object] = {}

    def fake_trainer(model_arg: str, **kwargs: object) -> object:
        seen["model"] = model_arg
        seen.update(kwargs)
        return SimpleNamespace(save_dir=str(tmp_path / "run"))

    result = train.train_yolo(
        "data.yaml", "yolo11n.pt", epochs=3, imgsz=320, batch=2, trainer=fake_trainer
    )
    assert result == tmp_path / "run"
    assert seen["model"] == "yolo11n.pt"
    assert seen["epochs"] == 3
    assert seen["imgsz"] == 320
    assert seen["data"] == "data.yaml"


def test_publish_weights_writes_sha256_sidecar(tmp_path: Path) -> None:
    best = tmp_path / "best.pt"
    best.write_bytes(b"weights")
    target = tmp_path / "data" / "weights" / "baseline_nano.pt"
    meta = train.publish_weights(best, target)
    assert target.read_bytes() == b"weights"
    assert meta["sha256"] == hashlib.sha256(b"weights").hexdigest()
    sidecar = json.loads((tmp_path / "data" / "weights" / "baseline_nano.pt.json").read_text())
    assert sidecar["sha256"] == meta["sha256"]


def test_export_weights_with_fake_exporter(tmp_path: Path) -> None:
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"pt")

    def fake_exporter(path: Path, fmt: str, imgsz: int) -> str:
        assert path == weights
        assert fmt == "onnx"
        assert imgsz == 640
        out = tmp_path / "best.onnx"
        out.write_bytes(b"onnx-bytes")
        return str(out)

    target = tmp_path / "data" / "weights" / "baseline_nano.onnx"
    meta = export_model.export_weights(
        weights, fmt="onnx", imgsz=640, copy_to=target, exporter=fake_exporter
    )
    assert target.read_bytes() == b"onnx-bytes"
    assert meta["sha256"] == hashlib.sha256(b"onnx-bytes").hexdigest()
    assert meta["is_dir"] is False
    sidecar = json.loads((tmp_path / "data" / "weights" / "baseline_nano.onnx.json").read_text())
    assert sidecar["sha256"] == meta["sha256"]
    with pytest.raises(ValueError, match="unsupported export format"):
        export_model.export_weights(weights, fmt="tflite")
    with pytest.raises(FileNotFoundError):
        export_model.export_weights(tmp_path / "missing.pt")


def _kitti_dataset(root: Path, train_count: int = 4) -> Path:
    for split, count in (("train", train_count), ("val", 1), ("test", 1)):
        (root / split / "images").mkdir(parents=True)
        (root / split / "labels").mkdir(parents=True)
        for index in range(count):
            stem = f"{split}_{index:02d}"
            Image.new("RGB", (100, 80), (10, 20, 30)).save(root / split / "images" / f"{stem}.jpg")
            lines = [
                "battery 0.0 0 0.0 10 10 50 40 0.0 0.0 0.0 0.0 0.0 0.0 0.0",
                "dice 0.0 0 0.0 20 20 60 60 0.0 0.0 0.0 0.0 0.0 0.0 0.0",
                "toycar 0.0 0 0.0 30 10 90 50 0.0 0.0 0.0 0.0 0.0 0.0 0.0",
                "candle 0.0 0 0.0 5 5 25 25 0.0 0.0 0.0 0.0 0.0 0.0 0.0",
            ]
            (root / split / "labels" / f"{stem}.txt").write_text(
                "\n".join(lines) + "\n", encoding="utf-8"
            )
    return root


def test_prep_public_yolo_maps_classes_and_drops_others(tmp_path: Path) -> None:
    source = _kitti_dataset(tmp_path / "dataset")
    out = tmp_path / "yolo"
    summary = prep_public_yolo.prepare_public_yolo(source, out, internal_val_frac=0.5, seed=0)
    train_boxes = summary["splits"]["train"]["boxes_by_class"]
    assert train_boxes == {"loose_battery": 4, "lookalike": 8}
    assert summary["splits"]["train"]["dropped_by_source_class"] == {"candle": 4}
    label = (out / "labels" / "train" / "train_00.txt").read_text(encoding="utf-8")
    lines = label.splitlines()
    assert len(lines) == 3
    # battery: x 10..50 of 100, y 10..40 of 80 -> cx 0.3, cy 0.3125, w 0.4, h 0.375
    assert lines[0] == "0 0.300000 0.312500 0.400000 0.375000"
    # dice -> lookalike (class 2); x 20..60, y 20..60 -> cx 0.4, cy 0.5, w 0.4, h 0.5
    assert lines[1] == "2 0.400000 0.500000 0.400000 0.500000"
    assert lines[2].startswith("2 ")
    # candle is dropped, never written.
    assert all(not line.startswith("3 ") for line in lines)


def test_prep_public_yolo_yaml_holds_out_official_val_and_test(tmp_path: Path) -> None:
    source = _kitti_dataset(tmp_path / "dataset", train_count=6)
    out = tmp_path / "yolo"
    summary = prep_public_yolo.prepare_public_yolo(source, out, internal_val_frac=0.5, seed=3)
    yaml_text = (out / "data.yaml").read_text(encoding="utf-8")
    assert "train: images/train_fit" in yaml_text
    assert "val: images/train_cal" in yaml_text
    assert "0: loose_battery" in yaml_text
    assert "1: battery_device" in yaml_text
    assert "2: lookalike" in yaml_text
    assert "images/val\n" not in yaml_text and "images/test" not in yaml_text
    assert "battery_device (1) has no public examples" in yaml_text
    # Official val and test are exported for reference, but not used by training.
    assert (out / "images" / "val" / "val_00.jpg").is_file()
    assert (out / "images" / "test" / "test_00.jpg").is_file()
    fit = {path.name for path in (out / "images" / "train_fit").glob("*.jpg")}
    cal = {path.name for path in (out / "images" / "train_cal").glob("*.jpg")}
    assert fit and cal and not (fit & cal)
    assert len(fit) + len(cal) == 6
    assert summary["internal_split"] == {"train_fit": len(fit), "train_cal": len(cal)}
    assert summary["splits"]["val"]["images"] == 1


def test_prep_public_yolo_rejects_unknown_class_and_bad_fraction(tmp_path: Path) -> None:
    source = _kitti_dataset(tmp_path / "dataset")
    label = source / "val" / "labels" / "val_00.txt"
    label.write_text("spaceship 0 0 0 1 1 2 2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unknown KITTI class"):
        prep_public_yolo.prepare_public_yolo(source, tmp_path / "out")
    with pytest.raises(ValueError, match="internal_val_frac"):
        prep_public_yolo.prepare_public_yolo(source, tmp_path / "out", internal_val_frac=1.0)
    with pytest.raises(FileNotFoundError, match="missing public split"):
        prep_public_yolo.prepare_public_yolo(tmp_path / "nope", tmp_path / "out")


def test_training_notebook_is_valid_json() -> None:
    notebook = json.loads((ROOT / "notebooks" / "train_colab.ipynb").read_text(encoding="utf-8"))
    assert notebook["nbformat"] == 4
    code = "\n".join("".join(cell["source"]) for cell in notebook["cells"])
    assert "scripts/train.py" in code
    assert "scripts/export_model.py" in code
    assert "files.download" in code


# --- capture ---------------------------------------------------------------


def test_capture_session_and_manifest(tmp_path: Path, capsys) -> None:
    session_dir = capture.create_session(tmp_path, "session_a", notes="test")
    assert (session_dir / "capture.json").is_file()
    Image.new("RGB", (8, 6), (1, 2, 3)).save(session_dir / "images" / "frame_000001.png")
    assert capture.main(["manifest", "--root", str(tmp_path), "--session", "session_a"]) == 0
    manifest = json.loads((session_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["kind"] == "capture_session"
    assert manifest["session"] == "session_a"
    assert manifest["n_frames"] == 1
    entry = manifest["frames"][0]
    assert entry["image"] == "images/frame_000001.png"
    image_path = session_dir / entry["image"]
    assert entry["sha256"] == hashlib.sha256(image_path.read_bytes()).hexdigest()
    assert "wrote manifest" in capsys.readouterr().out


@pytest.mark.parametrize("name", ["../evil", "a/b", "", ".hidden", "x" * 81])
def test_capture_rejects_bad_session_names(tmp_path: Path, name: str) -> None:
    with pytest.raises(ValueError, match="invalid session name"):
        capture.create_session(tmp_path, name)


def test_select_frame_indices() -> None:
    # 30 fps video, keep 2 fps -> every 15th frame.
    assert capture.select_frame_indices(20, 30.0, 2.0) == [0, 15]
    # Start at 1 s -> frame 30 is past the end of a 20-frame video.
    assert capture.select_frame_indices(20, 30.0, 2.0, start_s=1.0) == []
    assert capture.select_frame_indices(100, 30.0, 2.0, start_s=1.0, end_s=2.0) == [30, 45]
    assert capture.select_frame_indices(0, 30.0, 2.0) == []
    with pytest.raises(ValueError, match="sample_fps"):
        capture.select_frame_indices(10, 30.0, 0.0)


def test_capture_manifest_changes_when_image_changes(tmp_path: Path) -> None:
    session_dir = capture.create_session(tmp_path, "s1")
    image_path = session_dir / "images" / "a.png"
    Image.new("RGB", (4, 4), (0, 0, 0)).save(image_path)
    first = capture.build_capture_manifest(session_dir)
    Image.new("RGB", (4, 4), (255, 255, 255)).save(image_path)
    second = capture.build_capture_manifest(session_dir)
    assert first["frames"][0]["sha256"] != second["frames"][0]["sha256"]


# --- prelabel --------------------------------------------------------------


class _FakeDetector(Detector):
    classes = CLASSES

    def predict(self, image: np.ndarray, frame_id: int = 0) -> list[Detection]:
        if frame_id == 0:
            return [
                Detection(
                    class_name=ItemType.LOOSE_BATTERY,
                    score=0.9,
                    bbox=BBox(x1=0, y1=0, x2=10, y2=10),
                    frame_id=0,
                ),
                Detection(
                    class_name=ItemType.LOOKALIKE,
                    score=0.1,
                    bbox=BBox(x1=5, y1=5, x2=20, y2=20),
                    frame_id=0,
                ),
            ]
        return []


def test_prelabel_yolo_lines_are_normalised_and_sorted() -> None:
    detections = [
        Detection(
            class_name=ItemType.LOOKALIKE,
            score=0.5,
            bbox=BBox(x1=0, y1=0, x2=10, y2=10),
            frame_id=0,
        ),
        Detection(
            class_name=ItemType.LOOSE_BATTERY,
            score=0.8,
            bbox=BBox(x1=10, y1=20, x2=30, y2=60),
            frame_id=0,
        ),
    ]
    lines = prelabel.yolo_lines(detections, width=100, height=100, classes=CLASSES)
    assert lines == [
        "0 0.200000 0.400000 0.200000 0.400000",
        "2 0.050000 0.050000 0.100000 0.100000",
    ]
    assert prelabel.yolo_lines([], 100, 100, CLASSES) == []


def test_prelabel_session_writes_draft_labels_and_counts(tmp_path: Path) -> None:
    session_dir = capture.create_session(tmp_path, "s1")
    for index in range(2):
        Image.new("RGB", (40, 30), (10, 20, 30)).save(
            session_dir / "images" / f"frame_{index:06d}.png"
        )
    summary = prelabel.prelabel_session(
        session_dir, _FakeDetector(), CLASSES, min_conf=0.05, out_dir=session_dir / "prelabels"
    )
    assert summary["kind"] == "prelabel_draft"
    assert summary["n_images"] == 2
    assert summary["counts"]["loose_battery"] == 1
    assert summary["counts"]["lookalike"] == 1
    assert summary["counts"]["battery_device"] == 0
    assert set(summary["single_instance_classes"]) == {
        "loose_battery",
        "battery_device",
        "lookalike",
    }
    label = (session_dir / "prelabels" / "labels" / "frame_000000.txt").read_text()
    assert label.splitlines()[0].startswith("0 ")
    assert (session_dir / "prelabels" / "labels" / "frame_000001.txt").read_text() == ""
    draft = json.loads((session_dir / "prelabels" / "prelabels.json").read_text())
    assert draft["kind"] == "prelabel_draft"
    assert len(draft["items"]) == 2


def test_prelabel_session_rejects_missing_images(tmp_path: Path) -> None:
    (tmp_path / "images").mkdir()
    with pytest.raises(ValueError, match="no images"):
        prelabel.prelabel_session(tmp_path, _FakeDetector(), CLASSES)
    with pytest.raises(FileNotFoundError):
        prelabel.prelabel_session(tmp_path / "nope", _FakeDetector(), CLASSES)


# --- public replay session -------------------------------------------------


def test_public_replay_session_copies_only_battery_frames(tmp_path: Path) -> None:
    manifest = {
        "frames": [
            {"image": "dataset/val/images/a.jpg", "items": [{"cls": "lookalike"}]},
            {"image": "dataset/val/images/b.jpg", "items": [{"cls": "loose_battery"}]},
            {"image": "dataset/val/images/c.jpg", "items": [{"cls": "loose_battery"}]},
        ]
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    data_root = tmp_path / "data"
    (data_root / "dataset" / "val" / "images").mkdir(parents=True)
    for name in ("a", "b", "c"):
        (data_root / "dataset" / "val" / "images" / f"{name}.jpg").write_bytes(b"img")
    written = public_replay_session.build_session(
        manifest_path, data_root, tmp_path / "session", limit=5
    )
    assert [path.name for path in written] == ["000_b.jpg", "001_c.jpg"]
    meta = json.loads((tmp_path / "session" / "session.json").read_text(encoding="utf-8"))
    assert meta["frames"] == ["dataset/val/images/b.jpg", "dataset/val/images/c.jpg"]
    limited = public_replay_session.select_battery_frames(manifest, 1)
    assert [frame["image"] for frame in limited] == ["dataset/val/images/b.jpg"]


def test_public_replay_session_reports_bad_input(tmp_path: Path) -> None:
    empty = tmp_path / "manifest.json"
    empty.write_text(json.dumps({"frames": [{"image": "x.jpg", "items": []}]}), encoding="utf-8")
    assert (
        public_replay_session.main(
            ["--manifest", str(empty), "--data-root", str(tmp_path), "--out", str(tmp_path / "s")]
        )
        == 1
    )
    manifest = tmp_path / "ok.json"
    manifest.write_text(
        json.dumps({"frames": [{"image": "x.jpg", "items": [{"cls": "loose_battery"}]}]}),
        encoding="utf-8",
    )
    assert (
        public_replay_session.main(
            [
                "--manifest",
                str(manifest),
                "--data-root",
                str(tmp_path),
                "--out",
                str(tmp_path / "s"),
            ]
        )
        == 1
    )
