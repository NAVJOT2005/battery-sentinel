from __future__ import annotations

import json
from pathlib import Path

from sentinel.eval.manifest import sha256_file

REPO_ROOT = Path(__file__).resolve().parents[1]
SMOKE_DIR = REPO_ROOT / "samples" / "smoke"


def test_smoke_set_is_small_frozen_and_marked_synthetic() -> None:
    manifest = json.loads((SMOKE_DIR / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["synthetic"] is True
    assert manifest["eval_allowed"] is False
    assert manifest["count"] == 50
    assert len(manifest["frames"]) == 50
    pngs = sorted(p.name for p in SMOKE_DIR.glob("*.png"))
    assert len(pngs) == 50
    assert manifest["width"] <= 160 and manifest["height"] <= 120
    for frame in manifest["frames"]:
        assert sha256_file(SMOKE_DIR / frame["image"]) == frame["sha256"]
