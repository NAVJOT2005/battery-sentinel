from __future__ import annotations

import io
import json
from pathlib import Path

from PIL import Image
from rich.console import Console
from typer.testing import CliRunner

from sentinel.cli import app
from sentinel.config import Config
from sentinel.detect.base import Detector
from sentinel.eval.ablation import (
    CLOUD_SOURCE_LABEL,
    LOCAL_SOURCE_LABEL,
    MIXED_SOURCE_LABEL,
    markdown_summary,
    verifier_source_label,
)
from sentinel.eval.html_report import load_reports, render_eval_html
from sentinel.live import FrameResult, run_replay
from sentinel.live.console import ConsoleReporter, events_table, review_table, tracks_table
from sentinel.live.review import build_review_items, write_review_queue
from sentinel.schemas import (
    Alert,
    BBox,
    Detection,
    InspectEvent,
    ItemType,
    Track,
    Verdict,
)

runner = CliRunner()
BOX = BBox(x1=2.0, y1=2.0, x2=14.0, y2=14.0)


def _alert(track_id: int = 0, frame_id: int = 0) -> Alert:
    return Alert(
        alert_id=0,
        track_id=track_id,
        frame_id=frame_id,
        timestamp=float(frame_id),
        class_name=ItemType.LOOSE_BATTERY,
        score=0.9,
        bbox=BOX,
    )


def _event(
    status: str = "final",
    verdict: Verdict = Verdict.INSPECT,
    *,
    track_id: int = 0,
    frame_id: int = 0,
) -> InspectEvent:
    return InspectEvent(
        track_id=track_id,
        frame_id=frame_id,
        timestamp=float(frame_id),
        status=status,  # type: ignore[arg-type]
        verdict=verdict,
        item_type=ItemType.LOOSE_BATTERY,
        evidence_visible="cell visible",
        confidence=0.4,
        reason="ok",
        detector_score=0.6,
        detector_class=ItemType.LOOSE_BATTERY,
        provider_used="ollama",
        model="qwen3-vl:4b",
    )


class _ScriptedDetector(Detector):
    classes = ("loose_battery", "battery_device", "lookalike")

    def __init__(self, score: float) -> None:
        self.score = score

    def predict(self, image, frame_id: int = 0) -> list[Detection]:  # type: ignore[no-untyped-def]
        return [
            Detection(
                class_name=ItemType.LOOSE_BATTERY,
                score=self.score,
                bbox=BOX,
                frame_id=frame_id,
            )
        ]


def test_review_queue_lists_alerts_and_skips_clear_verdicts() -> None:
    events = [
        _event("provisional", Verdict.INSPECT, track_id=1, frame_id=2),
        _event("final", Verdict.CLEAR, track_id=1, frame_id=2),
        _event("final", Verdict.INSPECT, track_id=2, frame_id=3),
        _event("provisional", Verdict.INSPECT, track_id=3, frame_id=4),
    ]
    items = build_review_items([_alert(track_id=1, frame_id=2)], events)
    kinds = [(item["kind"], item["track_id"]) for item in items]
    assert kinds == [
        ("tier1_alert", 1),
        ("verifier_inspect", 2),
        ("verifier_timeout", 3),
    ]
    assert items[2]["priority"] == "high"
    assert items[2]["verdict"] == "inspect"


def test_review_queue_write_is_deterministic(tmp_path: Path) -> None:
    items = build_review_items([_alert()], [_event()])
    one = write_review_queue(items, tmp_path / "a.jsonl")
    two = write_review_queue(items, tmp_path / "b.jsonl")
    assert one.read_bytes() == two.read_bytes()
    first = json.loads(one.read_text(encoding="utf-8").splitlines()[0])
    assert first["review_id"].startswith("tier1_alert:")


def test_console_tables_render_tracks_verdicts_and_review() -> None:
    stream = io.StringIO()
    console = Console(file=stream, width=200, force_terminal=False, color_system=None)
    track = Track(
        track_id=0,
        class_name=ItemType.LOOSE_BATTERY,
        best_score=0.9,
        bbox=BOX,
        first_frame=0,
        last_frame=0,
        frames_seen=1,
    )
    events = [_event()]
    items = build_review_items([_alert()], events)
    console.print(tracks_table([track]))
    console.print(events_table(events))
    console.print(review_table(items))
    table_text = stream.getvalue()
    assert "loose_battery" in table_text
    assert "inspect" in table_text
    assert "tier1_alert" in table_text
    stream.seek(0)
    stream.truncate(0)
    reporter = ConsoleReporter(console)
    reporter.frame(FrameResult(frame_id=0, detections=(), tracks=(track,), events=tuple(events)))
    reporter.summary(events, items)
    text = stream.getvalue()
    assert "Frame 0 tracks" in text
    assert "loose_battery" in text
    assert "Review queue" in text


def test_replay_writes_review_queue_deterministically(tmp_path: Path) -> None:
    session = tmp_path / "session"
    images = session / "images"
    images.mkdir(parents=True)
    for index in range(3):
        Image.new("RGB", (32, 24), (30 + index, 40, 50)).save(images / f"frame_{index:06d}.png")
    config = Config.model_validate({"detector": {"conf_threshold": 0.5}})
    out_one = tmp_path / "one"
    out_two = tmp_path / "two"
    run_replay(
        session,
        config,
        out_one,
        detector=_ScriptedDetector(0.9),
        annotated_video=False,
    )
    run_replay(
        session,
        config,
        out_two,
        detector=_ScriptedDetector(0.9),
        annotated_video=False,
    )
    one = out_one / "review_queue.jsonl"
    two = out_two / "review_queue.jsonl"
    assert one.is_file()
    assert one.read_bytes() == two.read_bytes()
    entry = json.loads(one.read_text(encoding="utf-8").splitlines()[0])
    assert entry["kind"] == "tier1_alert"
    assert entry["track_id"] == 0


def test_html_report_renders_committed_reports_and_escapes(tmp_path: Path) -> None:
    baseline = json.loads(Path("eval/reports/baseline_public_v0.json").read_text(encoding="utf-8"))
    ablation = json.loads(Path("eval/reports/h1_ablation_v0.json").read_text(encoding="utf-8"))
    bench = json.loads(Path("eval/reports/bench_providers_v0.json").read_text(encoding="utf-8"))
    page = render_eval_html(
        [("Baseline", baseline), ("Ablation", ablation), ("Bench", bench)],
    )
    assert "<!DOCTYPE html>" in page
    assert "Zero-shot" not in page or "Baseline" in page
    assert "H1 is untested" in page
    assert "not_configured" in page
    assert "<script" not in page
    weird = render_eval_html([("<b>x</b>", {"kind": "unknown", "notes": "<script>"})])
    assert "&lt;b&gt;x&lt;/b&gt;" in weird
    assert "<script>" not in weird


def test_eval_html_cli_writes_file(tmp_path: Path) -> None:
    out = tmp_path / "report.html"
    result = runner.invoke(app, ["eval", "html", "--out", str(out)])
    assert result.exit_code == 0, result.output
    text = out.read_text(encoding="utf-8")
    assert "Battery Sentinel evaluation report" in text
    assert "Zero-shot baseline" in text
    loaded = load_reports([tmp_path / "missing.json"])
    assert loaded == []


def test_verifier_source_label_marks_local_model() -> None:
    assert verifier_source_label([("ollama", "qwen3-vl:4b")]) == LOCAL_SOURCE_LABEL
    assert verifier_source_label([("groq", "m")]) == CLOUD_SOURCE_LABEL
    assert verifier_source_label([("groq", "m"), ("ollama", "m")]) == MIXED_SOURCE_LABEL
    assert verifier_source_label([]) == "none"
    assert "not the cloud cascade" in LOCAL_SOURCE_LABEL
    report = {
        "status": "untested",
        "provider": {
            "source": LOCAL_SOURCE_LABEL,
            "used": [{"provider": "ollama", "model": "qwen3-vl:4b"}],
        },
        "dataset": {"name": "d"},
    }
    markdown = markdown_summary(report)
    assert "local model, not the cloud cascade" in markdown
    assert "qwen3-vl:4b" in markdown


def test_ablation_ollama_config_is_valid_and_local_only() -> None:
    config = Config.load("configs/ablation_ollama.yaml")
    assert [provider.name for provider in config.verify.providers] == ["ollama"]
    assert config.verify.providers[0].model_env == "SENTINEL_OLLAMA_MODEL"
    assert config.verify.providers[0].timeout_s >= 60.0
