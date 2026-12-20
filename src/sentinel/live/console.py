"""Rich console view for live and replay runs: tracks, verdicts and review queue.

The view prints to the terminal only. It never changes output files, so replay
determinism is kept.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from rich.console import Console
from rich.table import Table

from sentinel.live.engine import FrameResult
from sentinel.schemas import InspectEvent, Track


def tracks_table(tracks: Sequence[Track], *, title: str = "Tracks") -> Table:
    """Table of active tracks with class, score and frame span."""
    table = Table(title=title, header_style="bold")
    table.add_column("track", justify="right")
    table.add_column("class")
    table.add_column("best score", justify="right")
    table.add_column("frames")
    table.add_column("box")
    for track in tracks:
        box = track.bbox
        table.add_row(
            str(track.track_id),
            track.class_name.value,
            f"{track.best_score:.2f}",
            f"{track.first_frame}-{track.last_frame} ({track.frames_seen})",
            f"{box.x1:.0f},{box.y1:.0f},{box.x2:.0f},{box.y2:.0f}",
        )
    return table


def events_table(events: Sequence[InspectEvent], *, title: str = "Verifier verdicts") -> Table:
    """Table of inspect-band verdict events (provisional and final)."""
    table = Table(title=title, header_style="bold")
    table.add_column("track", justify="right")
    table.add_column("frame", justify="right")
    table.add_column("status")
    table.add_column("verdict")
    table.add_column("item type")
    table.add_column("detector", justify="right")
    table.add_column("provider")
    table.add_column("model")
    table.add_column("reason")
    for event in events:
        table.add_row(
            str(event.track_id),
            str(event.frame_id),
            event.status,
            event.verdict.value,
            event.item_type.value,
            f"{event.detector_score:.2f}",
            event.provider_used or "-",
            event.model or "-",
            event.reason,
        )
    return table


def review_table(items: Sequence[dict[str, Any]], *, title: str = "Review queue") -> Table:
    """Table of review-queue entries."""
    table = Table(title=title, header_style="bold")
    table.add_column("kind")
    table.add_column("track", justify="right")
    table.add_column("frame", justify="right")
    table.add_column("priority")
    table.add_column("class")
    table.add_column("score", justify="right")
    table.add_column("verdict")
    table.add_column("reason")
    for item in items:
        score = item.get("detector_score")
        table.add_row(
            str(item.get("kind", "")),
            str(item.get("track_id", "")),
            str(item.get("frame_id", "")),
            str(item.get("priority", "")),
            str(item.get("detector_class", "")),
            f"{score:.2f}" if isinstance(score, (int, float)) else "-",
            str(item.get("verdict") or "-"),
            str(item.get("reason", "")),
        )
    return table


class ConsoleReporter:
    """Print tracks and verdicts to a Rich console as frames are processed."""

    def __init__(self, console: Console | None = None, *, show_empty: bool = False) -> None:
        self.console = console or Console()
        self.show_empty = show_empty

    def frame(self, result: FrameResult) -> None:
        if not result.tracks and not result.events and not self.show_empty:
            return
        self.console.print(tracks_table(result.tracks, title=f"Frame {result.frame_id} tracks"))
        if result.events:
            self.console.print(
                events_table(result.events, title=f"Frame {result.frame_id} verdicts")
            )

    def summary(self, events: Sequence[InspectEvent], items: Sequence[dict[str, Any]]) -> None:
        if events:
            self.console.print(events_table(events))
        if items:
            self.console.print(review_table(items))


__all__ = ["ConsoleReporter", "events_table", "review_table", "tracks_table"]
