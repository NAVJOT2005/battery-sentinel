from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import compare_baselines  # noqa: E402


def _report(recall: float, *, dataset: str = "public_external_v0") -> dict:
    return {
        "dataset": {"name": dataset},
        "n": {"frames": 219, "items": 333, "hazard_items": 98, "non_hazard_items": 235},
        "evaluation": {"bootstrap_unit": "image cluster"},
        "detector": {"kind": "yolo", "model": "m", "weights_sha256": "abc"},
        "metrics": {
            "recall_at_budget": {
                "5": {
                    "available": True,
                    "value": recall,
                    "ci_low": 0.1,
                    "ci_high": 0.4,
                    "threshold": 0.3,
                    "n_hazards": 98,
                    "n_non_hazards": 235,
                }
            },
            "recall_at_threshold": {
                "0.25": {
                    "available": True,
                    "value": recall,
                    "ci_low": 0.2,
                    "ci_high": 0.5,
                    "precision": 0.6,
                    "false_alerts": 3,
                    "n_hazards": 98,
                    "n_non_hazards": 235,
                }
            },
        },
    }


def test_compare_reports_computes_delta_and_keeps_n() -> None:
    comparison = compare_baselines.compare_reports(_report(0.306), _report(0.5))
    assert comparison["n"]["frames"] == 219
    row = comparison["budgets"]["5"]
    assert row["zero_shot"]["n_hazards"] == 98
    assert row["trained"]["n_non_hazards"] == 235
    assert row["delta_recall"] == pytest.approx(0.194)
    assert "not own-capture accuracy" in comparison["caveat"]
    markdown = compare_baselines.comparison_markdown(comparison)
    assert "zero-shot" in markdown and "trained" in markdown
    assert "n hazard" in markdown
    assert "0.306" in markdown and "0.500" in markdown
    assert "not own-capture accuracy" in markdown


def test_compare_reports_rejects_mismatched_dataset_or_n() -> None:
    with pytest.raises(ValueError, match="different datasets"):
        compare_baselines.compare_reports(_report(0.3), _report(0.4, dataset="other"))
    other = _report(0.4)
    other["n"]["frames"] = 100
    with pytest.raises(ValueError, match="different n.frames"):
        compare_baselines.compare_reports(_report(0.3), other)


def test_compare_script_writes_reports(tmp_path: Path) -> None:
    zero = tmp_path / "zero.json"
    trained = tmp_path / "trained.json"
    zero.write_text(json.dumps(_report(0.3)), encoding="utf-8")
    trained.write_text(json.dumps(_report(0.4)), encoding="utf-8")
    out = tmp_path / "cmp.json"
    md = tmp_path / "cmp.md"
    args = [
        "--zero-shot",
        str(zero),
        "--trained",
        str(trained),
        "--out",
        str(out),
        "--markdown",
        str(md),
    ]
    assert compare_baselines.main(args) == 0
    assert json.loads(out.read_text(encoding="utf-8"))["kind"] == "baseline_comparison"
    assert "Zero-shot vs trained baseline" in md.read_text(encoding="utf-8")
    with pytest.raises(SystemExit):
        compare_baselines.main(
            [
                "--zero-shot",
                str(zero),
                "--trained",
                str(tmp_path / "missing.json"),
                "--out",
                str(out),
            ]
        )
