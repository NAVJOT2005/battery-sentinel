"""Crop extraction for the verifier. Only crops are sent, never full frames."""

from __future__ import annotations

import hashlib
import io
from dataclasses import dataclass

import numpy as np
from PIL import Image

from sentinel.schemas import BBox


@dataclass(frozen=True)
class Crop:
    image: np.ndarray  # RGB pixels
    png_bytes: bytes
    crop_hash: str
    width: int
    height: int


def crop_hash_of_pixels(image: np.ndarray) -> str:
    """Stable hash of RGB pixels and size. Independent of PNG encoder and OS."""
    array = np.ascontiguousarray(image, dtype=np.uint8)
    height, width = int(array.shape[0]), int(array.shape[1])
    digest = hashlib.sha256()
    digest.update(f"{width}x{height}:rgb:".encode("ascii"))
    digest.update(array.tobytes())
    return digest.hexdigest()


def extract_crop(image: np.ndarray, bbox: BBox, max_side_px: int = 512) -> Crop:
    """Cut ``bbox`` from an RGB frame, clamp to the frame, and limit the long side."""
    if max_side_px < 16:
        raise ValueError("max_side_px must be >= 16")
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("image must be an RGB array with shape (H, W, 3)")
    height, width = int(image.shape[0]), int(image.shape[1])
    x1 = int(round(max(0.0, bbox.x1)))
    y1 = int(round(max(0.0, bbox.y1)))
    x2 = int(round(min(float(width), bbox.x2)))
    y2 = int(round(min(float(height), bbox.y2)))
    if x2 <= x1 or y2 <= y1:
        raise ValueError("bbox has no overlap with the image")
    piece = Image.fromarray(np.ascontiguousarray(image[y1:y2, x1:x2])).convert("RGB")
    longest = max(piece.width, piece.height)
    if longest > max_side_px:
        scale = max_side_px / longest
        new_size = (
            max(1, int(round(piece.width * scale))),
            max(1, int(round(piece.height * scale))),
        )
        piece = piece.resize(new_size, Image.LANCZOS)
    buffer = io.BytesIO()
    piece.save(buffer, format="PNG", optimize=False)
    png_bytes = buffer.getvalue()
    pixels = np.asarray(piece, dtype=np.uint8)
    return Crop(
        image=pixels,
        png_bytes=png_bytes,
        crop_hash=crop_hash_of_pixels(pixels),
        width=piece.width,
        height=piece.height,
    )


def crop_from_image(image: np.ndarray, max_side_px: int = 512) -> Crop:
    """Crop a whole image (used for phone photos in the bench), limited by max side."""
    height, width = int(image.shape[0]), int(image.shape[1])
    return extract_crop(
        image,
        BBox(x1=0, y1=0, x2=float(width), y2=float(height)),
        max_side_px=max_side_px,
    )
