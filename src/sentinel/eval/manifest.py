"""Dataset manifest: item-level ground truth plus SHA-256 hashes.

Datasets stay out of git. A manifest is small, so it is committed: it names
every image, its session, its ground-truth item boxes and the SHA-256 of each
image. The harness refuses a manifest whose files are missing or changed.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from sentinel.schemas import ItemType

GT_CLASSES: tuple[str, ...] = tuple(t.value for t in ItemType if t is not ItemType.UNKNOWN)

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class DatasetIntegrityError(RuntimeError):
    """A manifest file is missing, or its hash does not match."""


class GroundTruthItem(_Model):
    """One physical item instance on one frame. Pixel coordinates, origin top-left."""

    item_id: str = Field(min_length=1)
    cls: str
    box: tuple[float, float, float, float] = Field(description="(x1, y1, x2, y2) in pixels.")

    @field_validator("cls")
    @classmethod
    def _known_class(cls, value: str) -> str:
        if value not in GT_CLASSES:
            raise ValueError(
                f"unknown ground-truth class {value!r}; expected one of {list(GT_CLASSES)}"
            )
        return value

    @field_validator("box")
    @classmethod
    def _box_ordered(
        cls, value: tuple[float, float, float, float]
    ) -> tuple[float, float, float, float]:
        x1, y1, x2, y2 = value
        if x2 <= x1 or y2 <= y1:
            raise ValueError("box must be (x1, y1, x2, y2) with x2 > x1 and y2 > y1")
        if x1 < -1e6 or y1 < -1e6 or x2 > 1e6 or y2 > 1e6:
            raise ValueError("box coordinates look wrong: use pixels, not normalised values")
        return value


class FrameRecord(_Model):
    image: str = Field(min_length=1)
    session: str = Field(min_length=1)
    items: tuple[GroundTruthItem, ...] = ()


class DatasetManifest(_Model):
    name: str = Field(min_length=1)
    synthetic: bool = False
    license: str = Field(min_length=1)
    source: str = Field(min_length=1)
    classes: tuple[str, ...]
    files: dict[str, str] = Field(
        default_factory=dict, description="Relative image path -> SHA-256."
    )
    frames: tuple[FrameRecord, ...]
    notes: str | None = None

    @field_validator("classes")
    @classmethod
    def _classes_known(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        unknown = sorted(set(value) - set(GT_CLASSES))
        if unknown:
            raise ValueError(f"manifest classes has unknown names: {unknown}")
        return value

    @field_validator("files")
    @classmethod
    def _hashes_well_formed(cls, value: dict[str, str]) -> dict[str, str]:
        for path, digest in value.items():
            if not _SHA256_RE.match(digest):
                raise ValueError(f"files[{path!r}] is not a lowercase SHA-256 hex digest")
        return value

    @model_validator(mode="after")
    def _manifest_consistent(self) -> DatasetManifest:
        if not self.frames:
            raise ValueError("manifest has no frames")
        seen_images: set[str] = set()
        seen_items: set[str] = set()
        for frame in self.frames:
            if frame.image in seen_images:
                raise ValueError(f"duplicate frame in manifest: {frame.image}")
            seen_images.add(frame.image)
            if frame.image not in self.files:
                raise ValueError(f"frame image is missing from files hashes: {frame.image}")
            for item in frame.items:
                if item.cls not in self.classes:
                    raise ValueError(
                        f"item {item.item_id!r} has class {item.cls!r}, "
                        f"which is not in manifest classes {list(self.classes)}"
                    )
                if item.item_id in seen_items:
                    raise ValueError(f"duplicate item_id {item.item_id!r}")
                seen_items.add(item.item_id)
        extra = sorted(set(self.files) - seen_images)
        if extra:
            raise ValueError(f"files has entries for images not used by any frame: {extra[:3]}")
        return self

    @property
    def sessions(self) -> list[str]:
        return sorted({frame.session for frame in self.frames})

    @property
    def n_items(self) -> int:
        return sum(len(frame.items) for frame in self.frames)


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_manifest(path: str | Path) -> DatasetManifest:
    raw = Path(path)
    if not raw.exists():
        raise FileNotFoundError(f"manifest not found: {raw}")
    data = json.loads(raw.read_text(encoding="utf-8"))
    return DatasetManifest.model_validate(data)


def verify_manifest_files(manifest: DatasetManifest, root: str | Path) -> None:
    """Check that every image exists under root and matches its manifest hash."""
    base = Path(root)
    problems: list[str] = []
    for frame in manifest.frames:
        image_path = base / frame.image
        if not image_path.is_file():
            problems.append(f"missing: {frame.image}")
            continue
        actual = sha256_file(image_path)
        expected = manifest.files[frame.image]
        if actual != expected:
            problems.append(f"hash mismatch: {frame.image}")
    if problems:
        shown = ", ".join(problems[:5])
        more = f" (+{len(problems) - 5} more)" if len(problems) > 5 else ""
        raise DatasetIntegrityError(f"{len(problems)} manifest file problem(s): {shown}{more}")
