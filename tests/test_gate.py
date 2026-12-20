from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
from typer.testing import CliRunner

from sentinel.cli import app
from sentinel.eval.gate import (
    gate_recall,
    gate_schema_validity,
    gate_smoke_set,
    run_gate,
)
from sentinel.schemas import BBox
from sentinel.verify.crop import extract_crop
from sentinel.verify.fixtures import FixtureEntry, write_fixtures
from sentinel.verify.prompt import PromptTemplate

ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / "eval" / "baselines" / "main.json"
CANDIDATE = ROOT / "eval" / "reports" / "baseline_public_v0.json"
FIXTURES = ROOT / "eval" / "fixtures" / "verify" / "replay_smoke.jsonl"
SMOKE = ROOT / "samples" / "smoke"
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


def _report(recall: float) -> dict:
    return {
        "metrics": {
            "recall_at_budget": {
                "5": {"available": True, "value": recall},
            }
        }
    }


def test_committed_baseline_passes_gate() -> None:
    assert BASELINE.is_file()
    result = run_gate(BASELINE, CANDIDATE, fixtures=[FIXTURES], smoke_dir=SMOKE)
    assert result.passed, result.failures
    names = {check.name for check in result.checks}
    assert names == {"recall_gate", "fixture_schema_validity", "smoke_set"}
    assert gate_schema_validity([FIXTURES]).passed is True
    assert gate_smoke_set(SMOKE).passed is True


def test_gate_fails_when_recall_drops_more_than_3_points(tmp_path: Path) -> None:
    baseline = _report(0.306)
    ok = gate_recall(baseline, _report(0.286))
    assert ok.passed is True
    assert "drop +0.0200" in ok.detail
    # Exactly 3 points is allowed; more than 3 points fails.
    assert gate_recall(baseline, _report(0.276)).passed is True
    failed = gate_recall(baseline, _report(0.275))
    assert failed.passed is False
    assert "drop +0.0310" in failed.detail
    assert "exceeds limit 0.03" in failed.detail
    worse = gate_recall(baseline, _report(0.20))
    assert worse.passed is False
    assert "exceeds limit" in worse.detail
    unavailable = gate_recall(baseline, {"metrics": {"recall_at_budget": {}}})
    assert unavailable.passed is False
    assert "missing" in unavailable.detail
    no_baseline = gate_recall({"metrics": {}}, _report(0.3))
    assert no_baseline.passed is False
    assert "baseline" in no_baseline.detail
    # A degraded candidate report makes the full gate fail.
    degraded = copy.deepcopy(json.loads(CANDIDATE.read_text(encoding="utf-8")))
    degraded["metrics"]["recall_at_budget"]["5"]["value"] -= 0.04
    degraded_path = tmp_path / "degraded.json"
    degraded_path.write_text(json.dumps(degraded), encoding="utf-8")
    result = run_gate(BASELINE, degraded_path, fixtures=[FIXTURES], smoke_dir=SMOKE)
    assert result.passed is False
    assert any("recall_gate" in failure for failure in result.failures)


def test_gate_fails_when_fixture_schema_is_invalid(tmp_path: Path) -> None:
    prompt = PromptTemplate.load()
    image = np.full((48, 64, 3), 100, dtype=np.uint8)
    crop = extract_crop(image, BBox(x1=0, y1=0, x2=40, y2=30), max_side_px=64)
    bad = FixtureEntry(
        provider="fixture",
        model="fixture-model",
        recorded_at="2026-12-19T00:00:00+00:00",
        prompt_sha256=prompt.sha256,
        crop_hash=crop.crop_hash,
        response='{"verdict": "not-a-verdict"}',
        schema_valid=False,
        crop_id="bad",
    )
    path = write_fixtures([bad], tmp_path / "bad.jsonl")
    check = gate_schema_validity([path])
    assert check.passed is False
    assert "0/1 fixture entries schema-valid" in check.detail
    assert "not-a-verdict" in check.detail or "schema validation failed" in check.detail
    # No fixtures at all also fails: 100% validity cannot be claimed with n=0.
    empty_check = gate_schema_validity([tmp_path / "missing.jsonl"])
    assert empty_check.passed is False
    assert "0/0" in empty_check.detail
    result = run_gate(BASELINE, CANDIDATE, fixtures=[path], smoke_dir=SMOKE)
    assert result.passed is False
    assert any("fixture_schema_validity" in failure for failure in result.failures)


def test_gate_fails_when_smoke_set_changes(tmp_path: Path) -> None:
    smoke = tmp_path / "smoke"
    smoke.mkdir()
    manifest = {
        "synthetic": True,
        "eval_allowed": False,
        "count": 1,
        "frames": [{"image": "a.png", "sha256": "0" * 64}],
    }
    (smoke / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (smoke / "a.png").write_bytes(b"not a png")
    check = gate_smoke_set(smoke)
    assert check.passed is False
    assert "hash mismatch" in check.detail
    assert gate_smoke_set(tmp_path / "missing").passed is False


def test_gate_cli_passes_and_fails_with_exit_codes(tmp_path: Path) -> None:
    result = runner.invoke(app, ["gate"])
    assert result.exit_code == 0, result.output
    assert "gate passed" in result.output
    candidate = tmp_path / "degraded.json"
    degraded = json.loads(CANDIDATE.read_text(encoding="utf-8"))
    degraded["metrics"]["recall_at_budget"]["5"]["value"] = 0.0
    candidate.write_text(json.dumps(degraded), encoding="utf-8")
    failed = runner.invoke(
        app,
        ["gate", "--candidate", str(candidate), "--fixtures", str(FIXTURES)],
    )
    assert failed.exit_code == 1
    assert "gate failed" in failed.output
    assert "recall_gate" in failed.output
