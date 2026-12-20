from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from typer.testing import CliRunner

from sentinel.cli import app
from sentinel.detect.base import Detector
from sentinel.eval import (
    DatasetIntegrityError,
    DatasetManifest,
    EvalError,
    FrameRecord,
    GroundTruthItem,
    ItemScore,
    dedupe_hashes,
    dhash,
    dhash_file,
    evaluate_manifest,
    load_manifest,
    minimum_resolvable_budget,
    recall_at_budget,
    recall_at_threshold,
    report_to_markdown,
    score_frame_items,
    sha256_file,
    split_by_session,
    verify_manifest_files,
)
from sentinel.eval.metrics import (
    count_unmatched_hazard_detections,
    iou_xyxy,
)
from sentinel.schemas import BBox, Detection, ItemType

runner = CliRunner()
CLASSES = ("loose_battery", "battery_device", "lookalike")


def _solid(path: Path, color: tuple[int, int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (32, 24), color).save(path)


def _write_manifest(tmp_path: Path, frames: list[dict], *, synthetic: bool = False) -> Path:
    files = {}
    for frame in frames:
        image_rel = frame["image"]
        image_path = tmp_path / image_rel
        if not image_path.exists():
            _solid(image_path, (40, 50, 60))
        files[image_rel] = sha256_file(image_path)
    data = {
        "name": "unit_test",
        "synthetic": synthetic,
        "license": "test",
        "source": "test",
        "classes": list(CLASSES),
        "files": files,
        "frames": frames,
    }
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def _item(item_id: str, cls: str, box: tuple[float, float, float, float]) -> dict:
    return {"item_id": item_id, "cls": cls, "box": list(box)}


def _detection(cls: ItemType, score: float, box: tuple[float, float, float, float]) -> Detection:
    return Detection(
        class_name=cls,
        score=score,
        bbox=BBox(x1=box[0], y1=box[1], x2=box[2], y2=box[3]),
        frame_id=0,
    )


# --- metrics ---------------------------------------------------------------


def test_iou_xyxy() -> None:
    assert iou_xyxy((0, 0, 10, 10), (0, 0, 10, 10)) == pytest.approx(1.0)
    assert iou_xyxy((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0
    assert iou_xyxy((0, 0, 10, 10), (0, 0, 10, 5)) == pytest.approx(0.5)


def test_score_frame_items_uses_hazard_class_and_iou() -> None:
    frame = FrameRecord(
        image="a.png",
        session="s",
        items=(
            GroundTruthItem(item_id="h1", cls="loose_battery", box=(0, 0, 10, 10)),
            GroundTruthItem(item_id="n1", cls="lookalike", box=(20, 0, 30, 10)),
            GroundTruthItem(item_id="h2", cls="battery_device", box=(40, 0, 50, 10)),
        ),
    )
    detections = [
        _detection(ItemType.LOOSE_BATTERY, 0.8, (0, 0, 10, 10)),  # hits h1
        _detection(ItemType.LOOKALIKE, 0.95, (20, 0, 30, 10)),  # lookalike class: ignored
        _detection(ItemType.BATTERY_DEVICE, 0.6, (19, 0, 31, 10)),  # hits n1 (false alert)
        _detection(ItemType.LOOSE_BATTERY, 0.4, (100, 100, 110, 110)),  # no item
    ]
    scores = {item.item_id: item for item in score_frame_items(frame, detections)}
    assert scores["h1"].score == pytest.approx(0.8) and scores["h1"].hazard
    assert scores["n1"].score == pytest.approx(0.6) and not scores["n1"].hazard
    assert scores["h2"].score == 0.0
    assert count_unmatched_hazard_detections(frame, detections) == 1


def test_recall_at_budget_allows_k_false_alerts() -> None:
    # 200 non-hazards, budget 0.5 per 100 -> expected 1.0, floor(0.5 * 200 / 100) = 1
    # allowed alert. Highest non-hazard score is 0.7; the 2nd is 0.6, so threshold is
    # 0.6 (alert if > 0.6).
    items = [ItemScore(f"h{i}", True, score, f"img{i}") for i, score in enumerate([0.9, 0.4, 0.2])]
    items += [ItemScore("n0", False, 0.7, "img10"), ItemScore("n1", False, 0.6, "img11")]
    items += [ItemScore(f"n{i}", False, 0.0, f"img{i}") for i in range(2, 200)]
    result = recall_at_budget(items, 0.5, per=100, n_boot=200, seed=1)
    assert result.available
    assert result.allowed_alerts == 1
    assert result.expected_alerts == pytest.approx(1.0)
    assert result.below_resolution is False
    assert result.warning is None
    assert result.threshold == pytest.approx(0.6)
    assert result.n_hazards == 3
    assert result.n_non_hazards == 200
    assert result.n_clusters == 200
    assert result.value == pytest.approx(1 / 3)
    assert result.ci_low is not None and result.ci_high is not None
    assert 0.0 <= result.ci_low <= result.value <= result.ci_high <= 1.0
    # deterministic for the same seed
    again = recall_at_budget(items, 0.5, per=100, n_boot=200, seed=1)
    assert (again.ci_low, again.ci_high) == (result.ci_low, result.ci_high)


def test_recall_at_budget_unit_is_configurable() -> None:
    # Same data and budget value, but per=1000 -> floor(0.5 * 200 / 1000) = 0 allowed.
    items = [ItemScore("h1", True, 0.9, "a"), ItemScore("h2", True, 0.4, "b")]
    items += [ItemScore("n0", False, 0.7, "c"), ItemScore("n1", False, 0.6, "d")]
    items += [ItemScore(f"n{i}", False, 0.0, f"e{i}") for i in range(2, 200)]
    result = recall_at_budget(items, 0.5, per=1000, n_boot=50, seed=0)
    assert result.allowed_alerts == 0
    assert result.expected_alerts == pytest.approx(0.1)
    assert result.below_resolution is True
    assert result.warning is not None and "25.00" not in result.warning
    assert "minimum resolvable budget" in result.warning


def test_recall_at_budget_warns_below_resolution() -> None:
    # 10 non-hazard items, budget 1 per 100 -> 0.1 expected alerts, below 1.
    items = [ItemScore("h1", True, 0.9, "a")]
    items += [ItemScore(f"n{i}", False, 0.0, f"n{i}") for i in range(10)]
    result = recall_at_budget(items, 1.0, per=100, n_boot=50, seed=0)
    assert result.allowed_alerts == 0
    assert result.expected_alerts == pytest.approx(0.1)
    assert result.below_resolution is True
    assert result.warning is not None
    assert "fewer than 1" in result.warning
    assert "10.00" in result.warning
    assert minimum_resolvable_budget(10, 100) == pytest.approx(10.0)
    assert minimum_resolvable_budget(0, 100) is None
    # 235 non-hazard items resolve a budget of about 0.426 per 100.
    assert minimum_resolvable_budget(235, 100) == pytest.approx(100 / 235)


def test_recall_at_budget_is_strict_above_threshold() -> None:
    # n = 200, budget 0.5 per 100 -> 1 false alert allowed. Scores: 0.5, 0.3, rest 0.
    # Threshold = 0.3. A hazard at exactly 0.3 does not alert; 0.31 does.
    items = [ItemScore("h1", True, 0.3, "a"), ItemScore("h2", True, 0.31, "b")]
    items += [ItemScore("n0", False, 0.5, "c"), ItemScore("n1", False, 0.3, "d")]
    items += [ItemScore(f"n{i}", False, 0.0, f"e{i}") for i in range(2, 200)]
    result = recall_at_budget(items, 0.5, per=100, n_boot=50, seed=0)
    assert result.threshold == pytest.approx(0.3)
    assert result.value == pytest.approx(0.5)


def test_recall_at_budget_unavailable_without_non_hazards() -> None:
    items = [ItemScore("h1", True, 0.9, "a"), ItemScore("h2", True, 0.5, "b")]
    result = recall_at_budget(items, 5.0, per=100, n_boot=10)
    assert not result.available
    assert result.value is None
    assert result.ci_low is None
    assert result.n_hazards == 2 and result.n_non_hazards == 0
    assert result.to_dict()["reason"]


def test_recall_at_budget_unavailable_without_hazards() -> None:
    result = recall_at_budget([ItemScore("n1", False, 0.2, "a")], 5.0, per=100, n_boot=10)
    assert not result.available
    assert result.n_non_hazards == 1 and result.n_hazards == 0


def test_recall_at_budget_rejects_bad_inputs() -> None:
    with pytest.raises(ValueError, match="budget"):
        recall_at_budget([ItemScore("h1", True, 0.5, "a")], 0.0)
    with pytest.raises(ValueError, match="per"):
        recall_at_budget([ItemScore("h1", True, 0.5, "a")], 1.0, per=0)


def test_recall_at_budget_bootstrap_resamples_images_not_boxes() -> None:
    # Image A holds 10 high-score hazards; images B and C hold one zero-score hazard each.
    # A box bootstrap would almost always keep at least one high hazard, so its CI would
    # not reach 0. A cluster bootstrap can miss image A, so the CI lower bound is 0.
    items = [ItemScore(f"ha{i}", True, 0.9, "imgA") for i in range(10)]
    items += [ItemScore("hb", True, 0.0, "imgB"), ItemScore("hc", True, 0.0, "imgC")]
    items += [ItemScore("na", False, 0.0, "imgA"), ItemScore("nb", False, 0.0, "imgB")]
    result = recall_at_threshold(items, 0.5, n_boot=2000, seed=0)
    assert result.n_clusters == 3
    assert result.ci_low == pytest.approx(0.0)


def test_recall_at_threshold_has_ci_precision_and_false_alerts() -> None:
    items = [
        ItemScore("h1", True, 0.9, "img1"),
        ItemScore("h2", True, 0.3, "img1"),
        ItemScore("n1", False, 0.7, "img2"),
        ItemScore("n2", False, 0.1, "img2"),
        ItemScore("n3", False, 0.0, "img3"),
    ]
    result = recall_at_threshold(items, 0.5, n_boot=100, seed=0)
    assert result.available
    assert result.n_clusters == 3
    assert result.value == pytest.approx(0.5)
    assert result.false_alerts == 1
    assert result.precision == pytest.approx(0.5)
    assert result.ci_low is not None and result.ci_high is not None
    assert result.ci_low <= result.value <= result.ci_high


def test_recall_at_threshold_precision_is_none_without_alerts() -> None:
    items = [ItemScore("h1", True, 0.1, "a"), ItemScore("n1", False, 0.1, "b")]
    result = recall_at_threshold(items, 0.5, n_boot=20, seed=0)
    assert result.value == pytest.approx(0.0)
    assert result.false_alerts == 0
    assert result.precision is None


# --- manifest --------------------------------------------------------------


def test_manifest_roundtrip_and_hashes(tmp_path: Path) -> None:
    path = _write_manifest(
        tmp_path,
        [
            {
                "image": "img/a.png",
                "session": "s1",
                "items": [_item("i1", "loose_battery", (0, 0, 5, 5))],
            }
        ],
    )
    manifest = load_manifest(path)
    assert manifest.n_items == 1
    assert manifest.sessions == ["s1"]
    verify_manifest_files(manifest, tmp_path)


def test_manifest_rejects_unknown_class(tmp_path: Path) -> None:
    path = _write_manifest(
        tmp_path,
        [{"image": "img/a.png", "session": "s1", "items": [_item("i1", "battery", (0, 0, 5, 5))]}],
    )
    with pytest.raises(ValueError, match="unknown ground-truth class"):
        load_manifest(path)


def test_manifest_rejects_inverted_box(tmp_path: Path) -> None:
    path = _write_manifest(
        tmp_path,
        [
            {
                "image": "img/a.png",
                "session": "s1",
                "items": [_item("i1", "lookalike", (5, 5, 1, 1))],
            }
        ],
    )
    with pytest.raises(ValueError, match="x2 > x1"):
        load_manifest(path)


def test_manifest_requires_hash_for_every_frame(tmp_path: Path) -> None:
    data = {
        "name": "t",
        "license": "test",
        "source": "test",
        "classes": list(CLASSES),
        "files": {},
        "frames": [{"image": "img/a.png", "session": "s1", "items": []}],
    }
    with pytest.raises(ValueError, match="missing from files"):
        DatasetManifest.model_validate(data)


def test_verify_manifest_detects_changed_file(tmp_path: Path) -> None:
    path = _write_manifest(tmp_path, [{"image": "img/a.png", "session": "s1", "items": []}])
    manifest = load_manifest(path)
    _solid(tmp_path / "img" / "a.png", (1, 2, 3))
    with pytest.raises(DatasetIntegrityError, match="hash mismatch"):
        verify_manifest_files(manifest, tmp_path)


def test_verify_manifest_detects_missing_file(tmp_path: Path) -> None:
    path = _write_manifest(tmp_path, [{"image": "img/a.png", "session": "s1", "items": []}])
    manifest = load_manifest(path)
    (tmp_path / "img" / "a.png").unlink()
    with pytest.raises(DatasetIntegrityError, match="missing"):
        verify_manifest_files(manifest, tmp_path)


# --- harness ---------------------------------------------------------------


class _ScriptedDetector(Detector):
    """Returns fixed detections per frame. Frame images are solid colours by index."""

    classes = CLASSES

    def __init__(self, detections_by_frame: dict[int, list[Detection]]) -> None:
        self.detections_by_frame = detections_by_frame

    def predict(self, image: np.ndarray, frame_id: int = 0) -> list[Detection]:
        return self.detections_by_frame.get(frame_id, [])


def test_evaluate_manifest_report_contains_metrics_and_n(tmp_path: Path) -> None:
    frames = []
    hazard_box = (0, 0, 10, 10)
    lookalike_box = (12, 0, 22, 10)
    for index in range(4):
        frames.append(
            {
                "image": f"img/f{index}.png",
                "session": "s1",
                "items": [
                    _item(f"h{index}", "loose_battery", hazard_box),
                    _item(f"n{index}", "lookalike", lookalike_box),
                ],
            }
        )
    path = _write_manifest(tmp_path, frames)
    manifest = load_manifest(path)
    # 2 of 4 hazards detected at 0.9; one lookalike gets a false 0.2; one unmatched detection.
    detections = {
        0: [_detection(ItemType.LOOSE_BATTERY, 0.9, hazard_box)],
        1: [_detection(ItemType.LOOSE_BATTERY, 0.9, hazard_box)],
        2: [_detection(ItemType.LOOSE_BATTERY, 0.2, lookalike_box)],
        3: [_detection(ItemType.LOOSE_BATTERY, 0.7, (100, 100, 110, 110))],
    }
    report = evaluate_manifest(
        manifest,
        tmp_path,
        _ScriptedDetector(detections),
        budgets=(5.0,),
        n_boot=50,
        kind="unit",
        detector_meta={"kind": "fake", "model": "fake", "conf_threshold": 0.0},
    )
    assert report["kind"] == "unit"
    assert report["n"]["frames"] == 4
    assert report["n"]["items"] == 8
    assert report["n"]["hazard_items"] == 4
    assert report["n"]["non_hazard_items"] == 4
    assert report["n"]["unmatched_hazard_detections"] == 1
    assert set(report["metrics"]["recall_at_budget"]) == {"5"}
    budget = report["metrics"]["recall_at_budget"]["5"]
    assert budget["available"]
    assert budget["n_hazards"] == 4 and budget["n_non_hazards"] == 4
    # n_non_hazards = 4, budget 5 per 100 -> expected 0.2 alerts, below resolution -> 0 allowed.
    assert budget["expected_alerts"] == pytest.approx(0.2)
    assert budget["below_resolution"] is True
    assert budget["allowed_alerts"] == 0
    # top non-hazard score is 0.2 -> threshold 0.2 -> 2/4 recalled.
    assert budget["value"] == pytest.approx(0.5)
    assert budget["ci_low"] <= budget["value"] <= budget["ci_high"]
    fixed = report["metrics"]["recall_at_threshold"]["0.50"]
    assert fixed["value"] == pytest.approx(0.5)
    assert fixed["precision"] == pytest.approx(1.0)
    assert fixed["false_alerts"] == 0
    assert report["evaluation"]["n_non_hazard"] == 4
    assert report["evaluation"]["min_resolvable_budget"] == pytest.approx(25.0)
    assert report["evaluation"]["granularity"] == "image-level"
    assert "not tracked video" in report["evaluation"]["tracking"]
    assert report["evaluation"]["n_boot"] == 50
    assert "image cluster" in report["evaluation"]["bootstrap_unit"]
    assert report["warnings"] and "fewer than 1" in report["warnings"][0]
    markdown = report_to_markdown(report)
    assert "Recall at false-alarm budget" in markdown
    assert "| 5 * | 0.20 | 0 |" in markdown
    assert "unmatched hazard-class" in markdown
    assert "n_non_hazard: 4" in markdown
    assert "Minimum resolvable budget: 25.000" in markdown
    assert "Bootstrap: 50 resamples" in markdown
    assert "image cluster" in markdown
    assert "not tracked video" in markdown
    assert "fewer than 1" in markdown
    assert "| 0.50 | 0.500 |" in markdown
    assert "| 1.000 | 0 | 4 | 4 |" in markdown


def test_evaluate_manifest_uses_configured_n_boot_in_report(tmp_path: Path) -> None:
    path = _write_manifest(
        tmp_path,
        [
            {
                "image": "img/a.png",
                "session": "s1",
                "items": [
                    _item("h1", "loose_battery", (0, 0, 10, 10)),
                    _item("n1", "lookalike", (12, 0, 22, 10)),
                ],
            }
        ],
    )
    manifest = load_manifest(path)
    detections = {0: [_detection(ItemType.LOOSE_BATTERY, 0.9, (0, 0, 10, 10))]}
    report = evaluate_manifest(
        manifest,
        tmp_path,
        _ScriptedDetector(detections),
        budgets=(1.0,),
        thresholds=(0.5,),
        n_boot=1234,
        seed=7,
    )
    assert report["evaluation"]["n_boot"] == 1234
    assert report["evaluation"]["seed"] == 7
    markdown = report_to_markdown(report)
    assert "Bootstrap: 1234 resamples, seed 7" in markdown


def test_eval_run_cli_uses_configured_n_boot_and_budget_per(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    frames = []
    for index in range(2):
        frames.append(
            {
                "image": f"img/f{index}.png",
                "session": "s1",
                "items": [
                    _item(f"h{index}", "loose_battery", (0, 0, 10, 10)),
                    _item(f"n{index}", "lookalike", (12, 0, 22, 10)),
                ],
            }
        )
    manifest_path = _write_manifest(tmp_path, frames)
    config_file = tmp_path / "cfg.yaml"
    config_file.write_text(
        "detector:\n  model: fake.pt\neval:\n  n_boot: 432\n  seed: 3\n"
        "  budget_per: 50\n  budgets: [1.0]\n  thresholds: [0.5]\n"
        "policy:\n  false_alarm_budget: 2\n",
        encoding="utf-8",
    )
    detections = {
        0: [_detection(ItemType.LOOSE_BATTERY, 0.9, (0, 0, 10, 10))],
        1: [_detection(ItemType.LOOSE_BATTERY, 0.9, (0, 0, 10, 10))],
    }
    monkeypatch.setattr("sentinel.detect.build_detector", lambda cfg: _ScriptedDetector(detections))
    out = tmp_path / "report.json"
    md = tmp_path / "report.md"
    result = runner.invoke(
        app,
        [
            "eval",
            "run",
            "--manifest",
            str(manifest_path),
            "--data-root",
            str(tmp_path),
            "--out",
            str(out),
            "--markdown",
            str(md),
            "--config",
            str(config_file),
        ],
    )
    assert result.exit_code == 0, result.output
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["evaluation"]["n_boot"] == 432
    assert report["evaluation"]["seed"] == 3
    assert report["evaluation"]["false_alarm_budget_per"] == 50
    assert set(report["metrics"]["recall_at_budget"]) == {"1", "2"}
    assert "Bootstrap: 432 resamples, seed 3" in md.read_text(encoding="utf-8")


def test_evaluate_manifest_rejects_synthetic(tmp_path: Path) -> None:
    path = _write_manifest(
        tmp_path, [{"image": "img/a.png", "session": "s1", "items": []}], synthetic=True
    )
    manifest = load_manifest(path)
    with pytest.raises(EvalError, match="synthetic"):
        evaluate_manifest(manifest, tmp_path, _ScriptedDetector({}))


def test_evaluate_manifest_requires_matching_iou(tmp_path: Path) -> None:
    path = _write_manifest(
        tmp_path,
        [
            {
                "image": "img/a.png",
                "session": "s1",
                "items": [_item("h1", "loose_battery", (0, 0, 10, 10))],
            }
        ],
    )
    manifest = load_manifest(path)
    # Box far away: IoU 0 -> score 0.
    report = evaluate_manifest(
        manifest,
        tmp_path,
        _ScriptedDetector({0: [_detection(ItemType.LOOSE_BATTERY, 0.99, (50, 50, 60, 60))]}),
        n_boot=20,
    )
    assert report["n"]["unmatched_hazard_detections"] == 1
    assert report["metrics"]["recall_at_threshold"]["0.50"]["value"] == pytest.approx(0.0)


def test_eval_run_cli_rejects_synthetic_manifest(tmp_path: Path) -> None:
    path = _write_manifest(
        tmp_path, [{"image": "img/a.png", "session": "s1", "items": []}], synthetic=True
    )
    config_file = tmp_path / "cfg.yaml"
    config_file.write_text("detector:\n  model: fake.pt\n", encoding="utf-8")
    result = runner.invoke(
        app,
        [
            "eval",
            "run",
            "--manifest",
            str(path),
            "--data-root",
            str(tmp_path),
            "--out",
            str(tmp_path / "report.json"),
            "--config",
            str(config_file),
        ],
    )
    assert result.exit_code == 1
    assert "synthetic" in result.output


# --- splits and phash ------------------------------------------------------


def _pattern(kind: str) -> np.ndarray:
    array = np.zeros((32, 32, 3), dtype=np.uint8)
    if kind == "gradient":
        array[:] = np.arange(32, dtype=np.uint8).reshape(1, 32, 1) * 8
    elif kind == "checker":
        for y in range(0, 32, 4):
            for x in range(0, 32, 4):
                array[y : y + 4, x : x + 4] = 255 if (x // 4 + y // 4) % 2 else 0
    elif kind == "stripes":
        for x in range(0, 32, 4):
            array[:, x : x + 4] = 200
    return array


def test_dhash_is_stable_and_separates_patterns() -> None:
    assert dhash(_pattern("gradient")) == dhash(_pattern("gradient"))
    assert dhash(_pattern("checker")) != dhash(_pattern("gradient"))
    assert dhash(_pattern("checker")) != dhash(_pattern("stripes"))


def test_dedupe_hashes_drops_near_duplicates() -> None:
    base = dhash(_pattern("checker"))
    duplicate = base ^ 0b11  # 2 bits different
    other = dhash(_pattern("gradient"))
    kept, dropped = dedupe_hashes([base, other, duplicate], max_hamming=4)
    assert kept == [0, 1]
    assert dropped == [(2, 0)]


def test_dhash_file(tmp_path: Path) -> None:
    path = tmp_path / "img.png"
    Image.fromarray(_pattern("checker")).save(path)
    assert dhash_file(path) == dhash(_pattern("checker"))


def _frame(name: str, session: str, item_id: str | None = None) -> FrameRecord:
    items = (
        (GroundTruthItem(item_id=item_id, cls="loose_battery", box=(0, 0, 5, 5)),)
        if item_id
        else ()
    )
    return FrameRecord(image=name, session=session, items=items)


def test_split_by_session_holds_out_whole_session() -> None:
    frames = [_frame("a.png", "s1"), _frame("b.png", "s1"), _frame("c.png", "s2")]
    split = split_by_session(frames, held_out_session="s2")
    assert split == {"train": [0, 1], "test": [2]}
    split_other = split_by_session(frames, held_out_session="s1")
    assert split_other == {"train": [2], "test": [0, 1]}


def test_committed_public_external_manifest_is_valid() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    manifest = load_manifest(repo_root / "eval" / "manifests" / "public_external_v0.json")
    assert manifest.synthetic is False
    assert manifest.name == "public_external_battery_dice_toycars_v0"
    assert manifest.classes == ("loose_battery", "lookalike")
    assert manifest.sessions == ["public_test", "public_val"]
    assert len(manifest.frames) == 209
    assert manifest.n_items == 318
    hazard = sum(
        1 for frame in manifest.frames for item in frame.items if item.cls == "loose_battery"
    )
    assert hazard == 97
    assert len(manifest.files) == 209


def test_split_by_session_needs_two_sessions_and_known_name() -> None:
    with pytest.raises(ValueError, match="not in manifest sessions"):
        split_by_session([_frame("a.png", "s1")], held_out_session="nope")
    with pytest.raises(ValueError, match="no frames for training"):
        split_by_session([_frame("a.png", "s1")], held_out_session="s1")
    with pytest.raises(ValueError, match="empty"):
        split_by_session([], held_out_session="s1")
