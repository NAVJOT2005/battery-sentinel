"""Make small synthetic sample frames so the source layer runs without a camera.

These are placeholder images, not training data. Real capture starts in P1.
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw

OUT_DIR = Path("samples/session_a")
SIZE = (320, 240)


def draw_frame(index: int) -> Image.Image:
    image = Image.new("RGB", SIZE, (58, 60, 64))
    draw = ImageDraw.Draw(image)
    # Conveyor band.
    draw.rectangle((0, 150, SIZE[0], SIZE[1]), fill=(92, 94, 98))
    # One item, moved a little each frame so the tracker has motion.
    offset = index * 24
    draw.rounded_rectangle(
        (40 + offset, 96, 96 + offset, 140),
        radius=8,
        fill=(180, 176, 168),
        outline=(120, 116, 110),
        width=2,
    )
    # A lookalike cylinder next to it.
    draw.rectangle((200 + offset // 2, 104, 220 + offset // 2, 142), fill=(210, 210, 205))
    return image


def main(count: int = 6) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for index in range(count):
        path = OUT_DIR / f"frame_{index:03d}.png"
        draw_frame(index).save(path)
    print(f"wrote {count} sample frames to {OUT_DIR}")


if __name__ == "__main__":
    main()
