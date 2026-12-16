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
