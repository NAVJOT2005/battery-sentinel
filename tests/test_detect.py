from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from sentinel.config import Config
from sentinel.detect import (
    ClassMismatchError,
    DetectorError,
    ModelLoadError,
    YoloDetector,
    build_detector,
    validate_class_names,
)
from sentinel.schemas import ItemType

CLASSES = ("loose_battery", "battery_device", "lookalike")


class _Boxes:
    def __init__(self, xyxy, conf, cls):
        self.xyxy = xyxy
        self.conf = conf
        self.cls = cls


class _Result:
    def __init__(self, boxes):
        self.boxes = boxes


class _FakeModel:
    def __init__(self, names, results=None):
        self.names = names
        self.results = results or []
        self.calls = []

    def predict(self, source, conf=0.25, imgsz=640, verbose=False):
        self.calls.append({"source": source, "conf": conf, "imgsz": imgsz, "verbose": verbose})
        return self.results


class _FakeWorldModel(_FakeModel):
    def __init__(self, names, results=None):
        super().__init__(names, results)
        self.set_classes_called = None

    def set_classes(self, classes):
        self.set_classes_called = classes
        self.names = {index: name for index, name in enumerate(classes)}


def _frame() -> np.ndarray:
    return np.zeros((32, 32, 3), dtype=np.uint8)


def test_validate_class_names_accepts_matching_names_in_any_container() -> None:
    names = {0: "loose_battery", 1: "battery_device", 2: "lookalike"}
    assert validate_class_names(names, CLASSES) == CLASSES
    assert validate_class_names(list(CLASSES), CLASSES) == CLASSES


def test_validate_class_names_rejects_different_names() -> None:
    with pytest.raises(ClassMismatchError, match="do not match detector.classes"):
        validate_class_names(["battery", "vape", "bottle"], CLASSES)


def test_validate_class_names_rejects_different_order() -> None:
    with pytest.raises(ClassMismatchError):
        validate_class_names(["battery_device", "loose_battery", "lookalike"], CLASSES)


def test_detector_fails_on_class_name_mismatch_at_load() -> None:
    model = _FakeModel({0: "battery", 1: "vape"})
    detector = YoloDetector("weights.pt", CLASSES, loader=lambda path: model)
    with pytest.raises(ClassMismatchError):
        detector.load()
    with pytest.raises(ClassMismatchError):
        detector.predict(_frame())


def test_detector_parses_boxes_and_class_indexes() -> None:
    result = _Result(_Boxes(xyxy=[[10, 12, 50, 60]], conf=[0.82], cls=[1]))
    model = _FakeModel({0: "loose_battery", 1: "battery_device", 2: "lookalike"}, [result])
    detector = YoloDetector("weights.pt", CLASSES, conf_threshold=0.4, loader=lambda path: model)
    detections = detector.predict(_frame(), frame_id=7)
    assert len(detections) == 1
    detection = detections[0]
    assert detection.class_name is ItemType.BATTERY_DEVICE
    assert detection.score == pytest.approx(0.82)
    assert (detection.bbox.x1, detection.bbox.y1, detection.bbox.x2, detection.bbox.y2) == (
        10,
        12,
        50,
        60,
    )
    assert detection.frame_id == 7
    call = model.calls[0]
    assert call["conf"] == pytest.approx(0.4)
    assert call["imgsz"] == 640
    assert call["verbose"] is False
    assert isinstance(call["source"], Image.Image)
    assert call["source"].mode == "RGB"


def test_detector_passes_rgb_pixels_to_model() -> None:
    frame = np.zeros((4, 4, 3), dtype=np.uint8)
    frame[..., 0] = 200
    frame[..., 1] = 100
    frame[..., 2] = 10
    model = _FakeModel({0: "loose_battery", 1: "battery_device", 2: "lookalike"}, [])
    detector = YoloDetector("weights.pt", CLASSES, loader=lambda path: model)
    detector.predict(frame)
    source = model.calls[0]["source"]
    assert source.getpixel((0, 0)) == (200, 100, 10)


def test_detector_skips_degenerate_boxes() -> None:
    result = _Result(_Boxes(xyxy=[[10, 10, 10, 20], [0, 0, 5, 5]], conf=[0.9, 0.3], cls=[0, 0]))
    model = _FakeModel({0: "loose_battery", 1: "battery_device", 2: "lookalike"}, [result])
    detector = YoloDetector("weights.pt", CLASSES, loader=lambda path: model)
    detections = detector.predict(_frame())
    assert len(detections) == 1
    assert detections[0].score == pytest.approx(0.3)


def test_detector_rejects_out_of_range_class_index() -> None:
    result = _Result(_Boxes(xyxy=[[0, 0, 5, 5]], conf=[0.5], cls=[9]))
    model = _FakeModel({0: "loose_battery", 1: "battery_device", 2: "lookalike"}, [result])
    detector = YoloDetector("weights.pt", CLASSES, loader=lambda path: model)
    with pytest.raises(DetectorError, match="class index"):
        detector.predict(_frame())


def test_world_detector_sets_prompts_and_maps_indexes_to_config_classes() -> None:
    result = _Result(_Boxes(xyxy=[[0, 0, 5, 5]], conf=[0.6], cls=[0]))
    model = _FakeWorldModel({}, [result])
    detector = YoloDetector(
        "world.pt",
        ("loose_battery", "battery_device"),
        kind="yoloworld",
        prompts={"loose_battery": "battery"},
        loader=lambda path: model,
    )
    detections = detector.predict(_frame())
    assert model.set_classes_called == ["battery", "battery_device"]
    assert detections[0].class_name is ItemType.LOOSE_BATTERY


def test_world_detector_requires_set_classes() -> None:
    model = _FakeModel({0: "loose_battery"})
    detector = YoloDetector(
        "world.pt", ("loose_battery",), kind="yoloworld", loader=lambda path: model
    )
    with pytest.raises(ModelLoadError, match="set_classes"):
        detector.load()


def test_model_without_names_fails_at_load() -> None:
    class _NoNames:
        names = None

    detector = YoloDetector("weights.pt", CLASSES, loader=lambda path: _NoNames())
    with pytest.raises(ModelLoadError, match="class names"):
        detector.load()


def test_build_detector_requires_model_path() -> None:
    with pytest.raises(ValueError, match="detector.model"):
        build_detector(Config())


def test_build_detector_uses_config_settings() -> None:
    cfg = Config.model_validate(
        {
            "detector": {
                "kind": "yoloworld",
                "model": "world.pt",
                "conf_threshold": 0.1,
                "classes": ["loose_battery"],
                "prompts": {"loose_battery": "battery"},
            },
            "live": {"imgsz": 320},
        }
    )
    detector = build_detector(cfg)
    assert isinstance(detector, YoloDetector)
    assert detector.model_path == "world.pt"
    assert detector.kind == "yoloworld"
    assert detector.conf_threshold == pytest.approx(0.1)
    assert detector.prompts == {"loose_battery": "battery"}
    assert detector.imgsz == 320
