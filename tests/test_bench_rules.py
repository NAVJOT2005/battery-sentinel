from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from typer.testing import CliRunner

from sentinel.cli import app
from sentinel.eval.manifest import sha256_file
from sentinel.schemas import BBox
from sentinel.verify.bench import (
    MIN_BENCH_CALLS,
    BenchCrop,
    bench_to_markdown,
    run_bench,
    select_bench_crops,
)
from sentinel.verify.crop import extract_crop
from sentinel.verify.prompt import PromptTemplate
from sentinel.verify.providers import PromptRequest, ProviderClient, ProviderHttpError

runner = CliRunner()
VALID_REPLY = json.dumps(
    {
        "verdict": "battery_visible",
        "item_type": "loose_battery",
        "evidence_visible": "metal cell visible",
        "confidence": 0.9,
        "reason": "cell",
    }
)


def _crop(index: int) -> BenchCrop:
    image = np.full((48, 64, 3), 10 + index, dtype=np.uint8)
    crop = extract_crop(image, BBox(x1=0, y1=0, x2=40, y2=30), max_side_px=64)
    return BenchCrop(crop_id=f"c{index}", source="public_external", crop=crop)


class _OkProvider(ProviderClient):
    def __init__(self, name: str, model: str, *, fail_after: int | None = None) -> None:
        self.name = name
        self.model = model
        self.timeout_s = 5.0
        self.rpm = 600
        self.calls = 0
        self.fail_after = fail_after

    def complete(self, request: PromptRequest) -> str:
        self.calls += 1
        if self.fail_after is not None and self.calls > self.fail_after:
            raise ProviderHttpError(f"{self.name}: HTTP 500", status_code=500)
        return VALID_REPLY


def test_bench_requires_at_least_30_crops_per_provider() -> None:
    prompt = PromptTemplate.from_text("bench", version="test")
    with pytest.raises(ValueError, match="at least 30 crops"):
        run_bench([_OkProvider("groq", "m")], [], [_crop(0), _crop(1)], prompt)
    assert MIN_BENCH_CALLS == 30


def test_bench_prints_n_beside_latency_and_warns_below_30() -> None:
    prompt = PromptTemplate.from_text("bench", version="test")
    crops = [_crop(index) for index in range(30)]
    report, _ = run_bench([_OkProvider("groq", "m")], [], crops, prompt, sleep=lambda _s: None)
    row = report["providers"][0]
    assert row["n_responses"] == 30
    assert row["p95_meaningful"] is True
    assert row["p95_warning"] is None
    assert row["latency_ms_p50"] is not None
    markdown = bench_to_markdown(report)
    assert "| groq | m | ok | True | 30 |" in markdown
    assert "(n=30)" in markdown
    assert "p95 is not meaningful" in markdown
    # 30 responses, one provider failing after 10 -> n=10 below the minimum.
    report2, _ = run_bench(
        [_OkProvider("groq", "m", fail_after=10)],
        [],
        crops,
        prompt,
        sleep=lambda _s: None,
    )
    row2 = report2["providers"][0]
    assert row2["n_responses"] == 10
    assert row2["p95_meaningful"] is False
    assert "not meaningful" in row2["p95_warning"]
    assert any("groq" in warning and "not meaningful" in warning for warning in report2["warnings"])
    assert "(n=10)" in bench_to_markdown(report2)


def _manifest(tmp_path: Path, frames: int, items_per_frame: int) -> tuple[Path, Path]:
    data_root = tmp_path / "public"
    (data_root / "images").mkdir(parents=True)
    files: dict[str, str] = {}
    frame_records = []
    for frame_index in range(frames):
        rel = f"images/f{frame_index}.png"
        image = np.full((80, 100, 3), 20 + frame_index, dtype=np.uint8)
        Image.fromarray(image).save(data_root / rel)
        files[rel] = sha256_file(data_root / rel)
        frame_records.append(
            {
                "image": rel,
                "session": "s1",
                "items": [
                    {
                        "item_id": f"i{frame_index}-{item_index}",
                        "cls": "loose_battery",
                        "box": [10, 10, 50, 40],
                    }
                    for item_index in range(items_per_frame)
                ],
            }
        )
    manifest = {
        "name": "tiny",
        "license": "CC0",
        "source": "test",
        "classes": ["loose_battery"],
        "files": files,
        "frames": frame_records,
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    return manifest_path, data_root


def test_select_bench_crops_fills_to_min_calls_with_own_first(tmp_path: Path) -> None:
    manifest_path, data_root = _manifest(tmp_path, frames=4, items_per_frame=2)
    own_dir = tmp_path / "own"
    own_dir.mkdir()
    Image.fromarray(np.full((60, 90, 3), 20, dtype=np.uint8)).save(own_dir / "p1.png")
    crops, summary = select_bench_crops(
        manifest_path, data_root, own_dir, own_limit=5, min_calls=5, max_side_px=64
    )
    assert summary["own_photos"] == 1
    assert summary["public_external"] == 4
    assert summary["total"] == 5
    assert summary["min_calls"] == 5
    assert summary["meets_min_calls"] is True
    assert [crop.source for crop in crops] == ["own_photo"] + ["public_external"] * 4
    # No own photos: public crops fill all calls.
    crops2, summary2 = select_bench_crops(
        manifest_path, data_root, tmp_path / "missing", min_calls=5, max_side_px=64
    )
    assert summary2["public_external"] == 5
    assert summary2["own_photos"] == 0
    assert summary2["meets_min_calls"] is True
    # Not enough crops available: summary says so.
    _, summary3 = select_bench_crops(
        manifest_path, data_root, tmp_path / "missing", min_calls=30, max_side_px=64
    )
    assert summary3["meets_min_calls"] is False
    assert any("requires at least 30 calls" in note for note in summary3["notes"])


def test_bench_cli_refuses_fewer_than_min_calls(tmp_path: Path) -> None:
    manifest_path, data_root = _manifest(tmp_path, frames=1, items_per_frame=1)
    out = tmp_path / "bench.json"
    result = runner.invoke(
        app,
        [
            "bench-providers",
            "--public-manifest",
            str(manifest_path),
            "--data-root",
            str(data_root),
            "--own-dir",
            str(tmp_path / "none"),
            "--only",
            "none",
            "--min-calls",
            "30",
            "--out",
            str(out),
        ],
    )
    assert result.exit_code == 1
    assert "need at least 30 crops" in result.output
    assert not out.exists()
