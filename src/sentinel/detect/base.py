"""Detector interface and the Ultralytics adapter.

The adapter fails at load time if the model's class names differ from
``detector.classes`` in the config. A model that was trained with other names
must not silently produce boxes for the wrong classes.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
from PIL import Image

from sentinel.config import Config
from sentinel.schemas import BBox, Detection, ItemType


class DetectorError(RuntimeError):
    """Base error for detector loading and inference."""


class ModelLoadError(DetectorError):
    """The detector model could not be loaded."""


class ClassMismatchError(ModelLoadError):
    """The model class names do not match ``detector.classes``."""


def _as_sequence(names: Any) -> tuple[str, ...]:
    if isinstance(names, Mapping):
        return tuple(str(names[key]) for key in sorted(names))
    return tuple(str(name) for name in names)


def validate_class_names(
    model_names: Sequence[str] | Mapping[int, str], expected: Sequence[str]
) -> tuple[str, ...]:
    """Raise ClassMismatchError unless the model names equal the config classes."""
    got = _as_sequence(model_names)
    want = tuple(expected)
    if got != want:
        raise ClassMismatchError(
            f"model class names {list(got)} do not match detector.classes {list(want)}"
        )
    return got


def _as_list(value: Any) -> list[Any]:
    if hasattr(value, "tolist"):
        return list(value.tolist())
    return list(value)


def detections_from_result(result: Any, classes: Sequence[str], frame_id: int) -> list[Detection]:
    """Turn one Ultralytics result into Detection objects. Uses class index order."""
    boxes = getattr(result, "boxes", None)
    if boxes is None:
        return []
    coords = _as_list(getattr(boxes, "xyxy", []))
    confs = _as_list(getattr(boxes, "conf", []))
    class_ids = _as_list(getattr(boxes, "cls", []))
    detections: list[Detection] = []
    for xyxy, conf, class_id in zip(coords, confs, class_ids, strict=True):
        index = int(class_id)
        if index < 0 or index >= len(classes):
            raise DetectorError(
                f"model returned class index {index}, but classes has {len(classes)}"
            )
        x1, y1, x2, y2 = (float(value) for value in xyxy)
        if x2 <= x1 or y2 <= y1:
            continue
        detections.append(
            Detection(
                class_name=ItemType(classes[index]),
                score=float(conf),
                bbox=BBox(x1=x1, y1=y1, x2=x2, y2=y2),
                frame_id=frame_id,
            )
        )
    return detections


class Detector(ABC):
    """A Tier-1 detector: RGB image in, zero or more detections out."""

    classes: tuple[str, ...]

    @abstractmethod
    def predict(self, image: np.ndarray, frame_id: int = 0) -> list[Detection]:
        """Run the detector on one RGB frame."""

    def close(self) -> None:  # noqa: B027  # pragma: no cover - optional for detectors
        """Release any handle the detector holds."""

    def __enter__(self) -> Detector:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def _default_loader(model_path: str) -> Any:
    try:
        from ultralytics import YOLO
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError(
            "ultralytics is needed for the detector: pip install -e '.[vision]'"
        ) from exc
    return YOLO(model_path)


class YoloDetector(Detector):
    """Ultralytics YOLO adapter.

    ``kind='yolo'`` loads a trained model and requires its class names to match
    the config exactly. ``kind='yoloworld'`` sets the open-vocabulary prompts
    from the config; the configured class names are the output names.
    """

    def __init__(
        self,
        model_path: str,
        classes: Sequence[str],
        conf_threshold: float = 0.35,
        kind: str = "yolo",
        prompts: Mapping[str, str] | None = None,
        loader: Callable[[str], Any] | None = None,
        imgsz: int = 640,
    ) -> None:
        if not model_path:
            raise ValueError("detector.model is not set in the config")
        if kind not in ("yolo", "yoloworld"):
            raise ValueError(f"unsupported detector kind: {kind!r}")
        self.model_path = model_path
        self.classes = tuple(classes)
        self.conf_threshold = conf_threshold
        self.kind = kind
        self.prompts = dict(prompts or {})
        self.imgsz = imgsz
        self._loader = loader or _default_loader
        self._model: Any = None

    def load(self) -> Any:
        if self._model is not None:
            return self._model
        model = self._loader(self.model_path)
        names = getattr(model, "names", None)
        if names is None:
            raise ModelLoadError(f"model {self.model_path} has no class names")
        if self.kind == "yoloworld":
            setter = getattr(model, "set_classes", None)
            if setter is None:
                raise ModelLoadError(f"model {self.model_path} does not support set_classes")
            prompt_list = [self.prompts.get(name, name) for name in self.classes]
            setter(prompt_list)
            got = _as_sequence(getattr(model, "names", names))
            if len(got) != len(self.classes):
                raise ClassMismatchError(
                    f"model has {len(got)} classes after set_classes, expected {len(self.classes)}"
                )
        else:
            validate_class_names(_as_sequence(names), self.classes)
        self._model = model
        return model

    def predict(self, image: np.ndarray, frame_id: int = 0) -> list[Detection]:
        model = self.load()
        # Ultralytics treats numpy arrays as BGR. A PIL image keeps our RGB order.
        results = list(
            model.predict(
                source=Image.fromarray(image),
                conf=self.conf_threshold,
                imgsz=self.imgsz,
                verbose=False,
            )
        )
        if not results:
            return []
        return detections_from_result(results[0], self.classes, frame_id)

    def close(self) -> None:
        self._model = None


def build_detector(config: Config) -> Detector:
    """Make the detector named in the config."""
    detector = config.detector
    if not detector.model:
        raise ValueError("detector.model is not set in the config")
    return YoloDetector(
        model_path=detector.model,
        classes=detector.classes,
        conf_threshold=detector.conf_threshold,
        kind=detector.kind,
        prompts=detector.prompts,
        imgsz=config.live.imgsz,
    )
