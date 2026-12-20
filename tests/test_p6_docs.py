from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import render_readme_results as render  # noqa: E402


def _baseline_report(recall: float = 0.5) -> dict:
    return {
        "kind": "public_external_zero_shot_baseline",
        "dataset": {"name": "synthetic_proxy", "notes": "easy negatives only."},
        "detector": {"kind": "yoloworld", "model": "m.pt", "weights_sha256": "abc"},
        "n": {"frames": 10, "items": 12, "hazard_items": 4, "non_hazard_items": 8},
        "metrics": {
            "recall_at_budget": {
                "5": {
                    "available": True,
                    "value": recall,
                    "ci_low": 0.1,
                    "ci_high": 0.9,
                    "threshold": 0.3,
                    "n_hazards": 4,
                    "n_non_hazards": 8,
                }
            },
            "recall_at_threshold": {
                "0.25": {
                    "available": True,
                    "value": 0.25,
                    "ci_low": 0.01,
                    "ci_high": 0.6,
                    "precision": 0.5,
                    "false_alerts": 2,
                    "n_hazards": 4,
                    "n_non_hazards": 8,
                }
            },
        },
    }


def _write(root: Path, name: str, payload: dict) -> None:
    reports = root / "eval" / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    (reports / name).write_text(json.dumps(payload), encoding="utf-8")


def test_render_results_uses_only_committed_reports(tmp_path: Path) -> None:
    _write(tmp_path, "baseline_public_v0.json", _baseline_report(recall=0.437))
    block = render.render_results(tmp_path)
    assert "0.437" in block
    assert "10 frames, 12 items (4 hazard, 8 non-hazard)" in block
    assert "Trained baseline" in block and "pending" in block
    assert "H1 ablation" not in block
    assert render.START_MARKER in block and render.END_MARKER in block


def test_render_results_includes_untested_ablation_and_not_configured_bench(tmp_path: Path) -> None:
    _write(tmp_path, "baseline_public_v0.json", _baseline_report())
    _write(
        tmp_path,
        "h1_ablation_v0.json",
        {
            "kind": "h1_ablation",
            "status": "untested",
            "reason": "H1 untested: no provider is configured.",
            "provider": {"source": "none"},
            "budgets": {},
        },
    )
    _write(
        tmp_path,
        "bench_providers_v0.json",
        {
            "kind": "provider_bench",
            "min_calls_required": 30,
            "providers": [
                {
                    "name": "groq",
                    "status": "not_configured",
                    "routable": False,
                    "n_attempted": 0,
                }
            ],
            "warnings": ["n=0 is below 30"],
        },
    )
    block = render.render_results(tmp_path)
    assert "Status: `untested`" in block
    assert "not_configured" in block
    assert "n=0 is below 30" in block


def test_update_and_check_readme_block(tmp_path: Path) -> None:
    _write(tmp_path, "baseline_public_v0.json", _baseline_report(recall=0.312))
    readme = tmp_path / "README.md"
    readme.write_text(
        f"# Title\n\n{render.START_MARKER}\nOLD_BLOCK\n{render.END_MARKER}\n\nAfter.\n",
        encoding="utf-8",
    )
    assert not render.check_readme(readme, tmp_path)
    updated = render.update_readme(readme, tmp_path)
    readme.write_text(updated, encoding="utf-8")
    assert "0.312" in readme.read_text(encoding="utf-8")
    assert "OLD_BLOCK" not in readme.read_text(encoding="utf-8")
    assert "After." in readme.read_text(encoding="utf-8")
    assert render.check_readme(readme, tmp_path)
    assert render.main(["--root", str(tmp_path), "--readme", str(readme), "--check"]) == 0


def test_committed_readme_results_match_committed_reports() -> None:
    assert render.check_readme(ROOT / "README.md", ROOT)
