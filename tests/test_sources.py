from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from sentinel.config import Config
from sentinel.sources import FolderSource, build_source


def _write_images(folder: Path, count: int, size: tuple[int, int] = (32, 24)) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for index in range(count):
        Image.new("RGB", size, (index * 20 % 255, 40, 60)).save(folder / f"frame_{index:03d}.png")


def test_folder_source_yields_sorted_frames(tmp_path: Path) -> None:
    _write_images(tmp_path, 3)
    source = FolderSource(tmp_path, session="session_a")
    frames = list(source.frames())
    assert [f.frame_id for f in frames] == [0, 1, 2]
    assert {f.session for f in frames} == {"session_a"}
    assert frames[0].image.shape == (24, 32, 3)
    assert frames[0].image.dtype == np.uint8
    assert frames[0].path is not None and frames[0].path.endswith("frame_000.png")


def test_folder_source_honours_limit(tmp_path: Path) -> None:
    _write_images(tmp_path, 5)
    frames = list(FolderSource(tmp_path, limit=2).frames())
    assert len(frames) == 2


def test_folder_source_loop_wraps(tmp_path: Path) -> None:
    _write_images(tmp_path, 2)
    frames = list(FolderSource(tmp_path, loop=True, limit=5).frames())
    assert [f.frame_id for f in frames] == [0, 1, 2, 3, 4]


def test_empty_folder_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="no image files"):
        FolderSource(tmp_path)


def test_missing_folder_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        FolderSource(tmp_path / "nope")


def test_build_source_from_config(tmp_path: Path) -> None:
    _write_images(tmp_path, 1)
    cfg = Config.model_validate(
        {"source": {"kind": "folder", "path": str(tmp_path), "session": "s1"}}
    )
    with build_source(cfg) as source:
        frame = next(source.frames())
    assert frame.session == "s1"
