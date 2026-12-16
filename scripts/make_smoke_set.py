"""Make a small frozen synthetic smoke set: 50 low-res frames plus a hash manifest.

These frames exercise the source layer and smoke tests only. They are marked
synthetic and are kept out of every evaluation split.
"""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

from PIL import Image, ImageDraw

OUT_DIR = Path("samples/smoke")
COUNT = 50
SIZE = (160, 120)
COLORS = [(180, 176, 168), (160, 120, 90), (120, 160, 200), (200, 200, 196)]


def draw_frame(index: int, rng: random.Random) -> Image.Image:
    shade = rng.randint(46, 70)
    image = Image.new("RGB", SIZE, (shade, shade + 2, shade + 4))
    draw = ImageDraw.Draw(image)
    # Conveyor band.
    draw.rectangle((0, 80, SIZE[0], SIZE[1]), fill=(92, 94, 98))
    # One item, at a random position on the band.
    x = rng.randint(6, 96)
    width = rng.randint(18, 36)
    top = rng.randint(44, 56)
    draw.rounded_rectangle(
        (x, top, x + width, top + 24),
        radius=4,
        fill=rng.choice(COLORS),
        outline=(60, 60, 60),
        width=1,
    )
    if index % 3 == 0:
        # A small terminal nub, like a cell.
        draw.rectangle((x + width - 6, top + 6, x + width, top + 14), fill=(210, 210, 206))
    # A small piece of background litter for variation.
    lx = rng.randint(110, 150)
    draw.ellipse((lx, 86, lx + 8, 92), fill=(70, 70, 74))
    return image


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(0)
    frames = []
    for index in range(COUNT):
        name = f"frame_{index:03d}.png"
        path = OUT_DIR / name
        draw_frame(index, rng).save(path)
        frames.append({"image": name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    manifest = {
        "name": "smoke_synthetic",
        "synthetic": True,
        "eval_allowed": False,
        "count": COUNT,
        "width": SIZE[0],
        "height": SIZE[1],
        "note": "Synthetic smoke frames only. Never use in an evaluation split.",
        "frames": frames,
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {COUNT} synthetic smoke frames to {OUT_DIR}")


if __name__ == "__main__":
    main()
