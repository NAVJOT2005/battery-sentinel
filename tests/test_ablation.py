from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from typer.testing import CliRunner

from sentinel.cli import app
from sentinel.eval.ablation import (
    HeldOutItem,
    VerifierVerdict,
    markdown_summary,
    record_verifier_verdicts,
    run_ablation,
    select_inspect_items,
    untested_report,
)
from sentinel.eval.manifest import DatasetManifest, sha256_file
from sentinel.schemas import BBox, ItemType, Verdict
from sentinel.verify.crop import extract_crop
from sentinel.verify.prompt import PromptTemplate
from sentinel.verify.router import VerifyOutcome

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


def _item(
    item_id: str,
    *,
    score: float,
    hazard: bool,
    session: str = "s1",
    image: str = "img.png",
) -> HeldOutItem:
    return HeldOutItem(
        item_id=item_id,
        image=image,
        session=session,
        cls="loose_battery" if hazard else "lookalike",
        hazard=hazard,
        box=(0.0, 0.0, 10.0, 10.0),
        score=score,
        cluster=image,
    )


def _verdict(verdict: Verdict, *, available: bool = True) -> VerifierVerdict:
    return VerifierVerdict(
        verdict=verdict,
        reason="ok",
        provider="groq" if available else "none",
        model="m" if available else "",
        available=available,
    )


def test_select_inspect_items_is_quota_aware_and_deterministic() -> None:
    items: list[HeldOutItem] = []
    for session in ("s1", "s2"):
        for index in range(2):
            items.append(
                _item(f"{session}-h{index}", score=0.5 + 0.05 * index, hazard=True, session=session)
            )
            items.append(
                _item(
                    f"{session}-n{index}", score=0.55 + 0.05 * index, hazard=False, session=session
                )
            )
    # Out-of-band items are never selected.
    items.append(_item("low", score=0.1, hazard=True, session="s1"))
    items.append(_item("high", score=0.95, hazard=False, session="s2"))
    selected, info = select_inspect_items(
        items, trigger_low=0.45, trigger_high=0.75, max_items=4, seed=0
    )
    assert info["n_candidates_in_band"] == 8
    assert info["n_selected"] == 4
    assert len(selected) == 4
    assert all(0.45 <= item.score < 0.75 for item in selected)
    assert info["n_selected_hazard"] == 2
    assert info["n_selected_non_hazard"] == 2
    # One pick from each (session, hazard) stratum.
    assert info["selected_by_stratum"] == {
        "s1|hazard": 1,
        "s1|non_hazard": 1,
        "s2|hazard": 1,
        "s2|non_hazard": 1,
    }
    again, _ = select_inspect_items(items, trigger_low=0.45, trigger_high=0.75, max_items=4, seed=0)
    assert [item.item_id for item in again] == [item.item_id for item in selected]
    # Asking for more than exists selects every candidate.
    all_items, info_all = select_inspect_items(
        items, trigger_low=0.45, trigger_high=0.75, max_items=100, seed=0
    )
    assert info_all["n_selected"] == 8
    assert len(all_items) == 8
    with pytest.raises(ValueError, match="max_items"):
        select_inspect_items(items, trigger_low=0.45, trigger_high=0.75, max_items=0)
    with pytest.raises(ValueError, match="trigger_low"):
        select_inspect_items(items, trigger_low=0.8, trigger_high=0.7)


def test_ablation_untested_without_usable_verdicts() -> None:
    items = [_item("h1", score=0.9, hazard=True), _item("n1", score=0.1, hazard=False)]
    verdicts = {"h1": _verdict(Verdict.INSPECT, available=False)}
    result = run_ablation(
        items,
        verdicts=verdicts,
        trigger_low=0.45,
        trigger_high=0.75,
        budgets=(5.0,),
    )
    assert result["status"] == "untested"
    assert result["budgets"] == {}


def test_ablation_matches_recall_and_reports_inspect_and_retractions() -> None:
    items: list[HeldOutItem] = []
    for index in range(4):
        items.append(_item(f"h-high-{index}", score=0.9, hazard=True))
    for index in range(2):
        items.append(_item(f"h-band-{index}", score=0.6, hazard=True))
    for index in range(4):
        items.append(_item(f"h-low-{index}", score=0.2, hazard=True))
    for index in range(3):
        items.append(_item(f"n-band-{index}", score=0.6, hazard=False))
    for index in range(37):
        items.append(_item(f"n-low-{index}", score=0.1, hazard=False))
    verdicts = {
        "h-band-0": _verdict(Verdict.BATTERY_VISIBLE),
        "h-band-1": _verdict(Verdict.LIKELY_CONTAINS),
        "n-band-0": _verdict(Verdict.CLEAR),
        "n-band-1": _verdict(Verdict.CLEAR),
        "n-band-2": _verdict(Verdict.INSPECT),
    }
    result = run_ablation(
        items,
        verdicts=verdicts,
        trigger_low=0.45,
        trigger_high=0.75,
        budgets=(5.0,),
        budget_per=100,
        n_boot=40,
        seed=0,
    )
    assert result["status"] == "ok"
    assert result["n_hazards"] == 10
    assert result["n_non_hazards"] == 40
    entry = result["budgets"]["5"]
    detector = entry["detector_only"]
    assert detector["recall"] == pytest.approx(0.4)
    assert detector["threshold"] == pytest.approx(0.6)
    assert detector["false_alerts"] == 0
    assert detector["alerts_per_100_non_hazard"] == pytest.approx(0.0)
    verifier = entry["with_verifier"]
    assert verifier is not None
    assert verifier["matched_recall"] is True
    assert verifier["target_recall"] == pytest.approx(0.4)
    # Verifier clears false positives and its verdicts let recall rise to 1.0.
    assert verifier["recall"] == pytest.approx(1.0)
    assert verifier["false_alerts"] == 0
    assert verifier["alerts_per_100_non_hazard"] == pytest.approx(0.0)
    # At threshold 0.1 every item above it had a provisional Tier-1 alert.
    assert verifier["provisional_alerts"] == 13
    assert verifier["retractions"] == 3
    assert verifier["timeouts"] == 0
    assert verifier["inspect_rate"] == pytest.approx(1 / 50)
    assert verifier["inspect_yield"] == pytest.approx(0.0)
    assert verifier["n_hazard"] == 10
    assert verifier["n_non_hazard"] == 40
    for key in (
        "recall_ci_low",
        "recall_ci_high",
        "alerts_ci_low",
        "alerts_ci_high",
        "inspect_rate_ci_low",
        "inspect_rate_ci_high",
        "inspect_yield_ci_low",
        "inspect_yield_ci_high",
    ):
        assert key in verifier
    markdown = markdown_summary({"status": "ok", "budgets": result["budgets"], **result})
    assert "detector + verifier" in markdown
    assert "retractions" in markdown
    assert "provisional alerts" in markdown


def test_ablation_timeout_keeps_provisional_alert() -> None:
    items: list[HeldOutItem] = []
    for index in range(4):
        items.append(_item(f"h{index}", score=0.6, hazard=True))
    for index in range(4):
        items.append(_item(f"n{index}", score=0.6, hazard=False))
    for index in range(8):
        items.append(_item(f"e{index}", score=0.05, hazard=False))
    # Only one hazard has a verdict; the rest time out and keep their provisional alert.
    verdicts = {"h0": _verdict(Verdict.BATTERY_VISIBLE)}
    result = run_ablation(
        items,
        verdicts=verdicts,
        trigger_low=0.45,
        trigger_high=0.75,
        budgets=(40.0,),
        budget_per=100,
        n_boot=10,
        seed=0,
    )
    entry = result["budgets"]["40"]
    detector = entry["detector_only"]
    # 4 allowed non-hazard alerts -> threshold 0.05 -> all 4 hazard items alert.
    assert detector["recall"] == pytest.approx(1.0)
    verifier = entry["with_verifier"]
    assert verifier is not None
    assert verifier["matched_recall"] is True
    assert verifier["recall"] == pytest.approx(1.0)
    # The 3 unverified hazard items and the 4 non-hazard items time out and keep
    # their provisional Tier-1 alerts. Nothing is retracted.
    assert verifier["timeouts"] == 7
    assert verifier["retractions"] == 0
    assert verifier["false_alerts"] == 4


class _StubRouter:
    def __init__(self, *, available: bool = True) -> None:
        self.available = available

    def verify(self, crop, *, detector_score: float) -> VerifyOutcome:
        del crop, detector_score
        if not self.available:
            return VerifyOutcome(
                verdict=Verdict.INSPECT,
                item_type=ItemType.UNKNOWN,
                evidence_visible="",
                confidence=0.0,
                reason="provider_unavailable",
                provider_used="none",
                model="",
                latency_ms=0.0,
                time_to_verdict_ms=0.0,
            )
        return VerifyOutcome(
            verdict=Verdict.BATTERY_VISIBLE,
            item_type=ItemType.LOOSE_BATTERY,
            evidence_visible="metal cell visible",
            confidence=0.9,
            reason="cell",
            provider_used="groq",
            model="m",
            latency_ms=10.0,
            time_to_verdict_ms=20.0,
            raw_reply=VALID_REPLY,
        )


def _tiny_manifest(tmp_path: Path) -> tuple[DatasetManifest, Path]:
    (tmp_path / "images").mkdir()
    image = np.full((48, 64, 3), 100, dtype=np.uint8)
    Image.fromarray(image).save(tmp_path / "images" / "a.png")
    digest = sha256_file(tmp_path / "images" / "a.png")
    manifest = DatasetManifest.model_validate(
        {
            "name": "tiny",
            "license": "test",
            "source": "test",
            "classes": ["loose_battery", "lookalike"],
            "files": {"images/a.png": digest},
            "frames": [
                {
                    "image": "images/a.png",
                    "session": "s1",
                    "items": [
                        {"item_id": "b1", "cls": "loose_battery", "box": [0, 0, 40, 30]},
                    ],
                }
            ],
        }
    )
    return manifest, tmp_path


def test_record_verifier_verdicts_writes_fixture_once(tmp_path: Path) -> None:
    manifest, root = _tiny_manifest(tmp_path)
    prompt = PromptTemplate.from_text("ablation prompt", version="test")
    item = HeldOutItem(
        item_id="b1",
        image="images/a.png",
        session="s1",
        cls="loose_battery",
        hazard=True,
        box=(0.0, 0.0, 40.0, 30.0),
        score=0.6,
        cluster="images/a.png",
    )
    verdicts, fixtures, attempts = record_verifier_verdicts(
        [item],
        manifest,
        root,
        _StubRouter(),  # type: ignore[arg-type]
        prompt,
        max_side_px=64,
        recorded_at="2026-12-19T00:00:00+00:00",
    )
    assert verdicts["b1"].available is True
    assert verdicts["b1"].verdict is Verdict.BATTERY_VISIBLE
    assert len(fixtures) == 1
    assert fixtures[0].response == VALID_REPLY
    assert fixtures[0].provider == "groq"
    assert fixtures[0].prompt_sha256 == prompt.sha256
    assert fixtures[0].crop_id == "b1"
    image = np.full((48, 64, 3), 100, dtype=np.uint8)
    expected_crop = extract_crop(image, BBox(x1=0, y1=0, x2=40, y2=30), max_side_px=64)
    assert fixtures[0].crop_hash == expected_crop.crop_hash
    assert attempts[0]["usable"] is True
    # Provider unavailable: no fixture, verdict marked unavailable.
    verdicts2, fixtures2, _ = record_verifier_verdicts(
        [item],
        manifest,
        root,
        _StubRouter(available=False),  # type: ignore[arg-type]
        prompt,
        max_side_px=64,
        recorded_at="2026-12-19T00:00:00+00:00",
    )
    assert fixtures2 == []
    assert verdicts2["b1"].available is False
    assert verdicts2["b1"].reason == "provider_unavailable"


def test_ablation_untested_report_and_markdown() -> None:
    report = untested_report(
        manifest_name="public_external_battery_dice_toycars_v0",
        reason="H1 untested: no provider is configured.",
    )
    assert report["status"] == "untested"
    assert report["budgets"] == {}
    markdown = markdown_summary(report)
    assert "H1 is untested" in markdown
    assert "fabricated" in markdown


def test_eval_ablation_cli_writes_untested_report_without_provider(tmp_path: Path) -> None:
    out = tmp_path / "ablation.json"
    markdown = tmp_path / "ablation.md"
    result = runner.invoke(
        app,
        [
            "eval",
            "ablation",
            "--manifest",
            "eval/manifests/public_external_v0.json",
            "--config",
            "configs/default.yaml",
            "--provider",
            "none",
            "--out",
            str(out),
            "--markdown",
            str(markdown),
        ],
    )
    assert result.exit_code == 0, result.output
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["status"] == "untested"
    assert "no provider" in report["reason"]
    assert report["budgets"] == {}
    assert "H1 is untested" in markdown.read_text(encoding="utf-8")
