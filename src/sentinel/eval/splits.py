"""Perceptual-hash dedupe and session-based splits.

Rules from the brief: split by item and session, hold out a whole session, and
remove near-duplicate frames with a perceptual hash before splitting.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
from PIL import Image

from sentinel.eval.manifest import FrameRecord


def dhash(image: np.ndarray, hash_size: int = 8) -> int:
    """Difference hash of an RGB image as an integer of ``hash_size**2`` bits."""
    gray = Image.fromarray(image).convert("L").resize((hash_size + 1, hash_size))
    pixels = np.asarray(gray, dtype=np.int16)
    bits = pixels[:, 1:] > pixels[:, :-1]
    value = 0
    for bit in bits.flatten():
        value = (value << 1) | int(bit)
    return value


def dhash_file(path: str | Path, hash_size: int = 8) -> int:
    with Image.open(path) as handle:
        rgb = np.asarray(handle.convert("RGB"))
    return dhash(rgb, hash_size=hash_size)


def hamming(a: int, b: int) -> int:
    """Number of different bits between two hashes."""
    return (a ^ b).bit_count()


def dedupe_hashes(
    hashes: Sequence[int], max_hamming: int = 4
) -> tuple[list[int], list[tuple[int, int]]]:
    """Keep the first hash of each near-duplicate group.

    Returns ``(kept_indices, dropped)`` where each dropped entry is
    ``(dropped_index, kept_index)``.
    """
    kept: list[int] = []
    dropped: list[tuple[int, int]] = []
    for index, value in enumerate(hashes):
        duplicate_of = next(
            (k for k in kept if hamming(hashes[k], value) <= max_hamming),
            None,
        )
        if duplicate_of is None:
            kept.append(index)
        else:
            dropped.append((index, duplicate_of))
    return kept, dropped


def split_by_session(frames: Sequence[FrameRecord], held_out_session: str) -> dict[str, list[int]]:
    """Put frames of the held-out session in ``test`` and the rest in ``train``.

    Item ids are unique across a manifest, so no item can appear in both splits.
    """
    if not frames:
        raise ValueError("cannot split an empty manifest")
    sessions = sorted({frame.session for frame in frames})
    if held_out_session not in sessions:
        raise ValueError(
            f"held-out session {held_out_session!r} is not in manifest sessions {sessions}"
        )
    train = [i for i, frame in enumerate(frames) if frame.session != held_out_session]
    test = [i for i, frame in enumerate(frames) if frame.session == held_out_session]
    if not train:
        raise ValueError(
            f"held-out session {held_out_session!r} leaves no frames for training "
            f"(manifest sessions: {sessions})"
        )
    return {"train": train, "test": test}
