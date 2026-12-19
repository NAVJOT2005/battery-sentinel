"""Non-blocking verifier worker queue.

The frame loop calls ``submit`` and ``poll`` only. Both return at once, so a
slow provider never slows the frame loop and Tier-1 alerts never wait.

Drop policy when the queue is full:
- remove the oldest low-priority task, log it, and enqueue the new task
- if every queued task is high priority, drop the new task and log it

Priority: inspect-band tracks in the upper half of the band are high priority.
Tracks in the lower half are low priority. A re-verification request uses the
same rule from its current score.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Any

from sentinel.schemas import ItemType, Verdict
from sentinel.verify.crop import Crop
from sentinel.verify.router import Router, VerifyOutcome

PRIORITY_HIGH = 0
PRIORITY_LOW = 1

logger = logging.getLogger("sentinel.verify")


@dataclass(frozen=True)
class VerifyTask:
    request_id: int
    track_id: int
    frame_id: int
    timestamp: float
    crop: Crop
    detector_score: float
    detector_class: ItemType
    detected_monotonic: float
    priority: int = PRIORITY_LOW


@dataclass(frozen=True)
class VerifyResult:
    track_id: int
    frame_id: int
    timestamp: float
    detector_score: float
    detector_class: ItemType
    outcome: VerifyOutcome
    request_id: int


class VerifyQueue:
    """Bounded task queue with one worker thread calling the router."""

    def __init__(
        self,
        router: Router,
        max_queue: int = 4,
        logger_: logging.Logger | None = None,
    ) -> None:
        if max_queue < 1:
            raise ValueError("max_queue must be >= 1")
        self.router = router
        self.max_queue = max_queue
        self._log = logger_ or logger
        self._tasks: deque[VerifyTask] = deque()
        self._results: deque[VerifyResult] = deque()
        self._dropped: list[dict[str, Any]] = []
        self._condition = threading.Condition()
        self._closed = False
        self._in_flight = False
        self._next_request_id = 0
        self._worker = threading.Thread(
            target=self._worker_loop, name="sentinel-verify", daemon=True
        )
        self._worker.start()

    def next_request_id(self) -> int:
        with self._condition:
            request_id = self._next_request_id
            self._next_request_id += 1
            return request_id

    def submit(self, task: VerifyTask) -> str:
        """Add a task without blocking. Returns the queue status string."""
        with self._condition:
            if len(self._tasks) >= self.max_queue:
                victim_index = next(
                    (
                        index
                        for index, queued in enumerate(self._tasks)
                        if queued.priority == PRIORITY_LOW
                    ),
                    None,
                )
                if victim_index is not None:
                    victim = self._tasks[victim_index]
                    del self._tasks[victim_index]
                    record = {
                        "reason": "queue_full_dropped_oldest_low",
                        "track_id": victim.track_id,
                        "request_id": victim.request_id,
                        "frame_id": victim.frame_id,
                    }
                    self._dropped.append(record)
                    self._log.warning(
                        "verifier queue full: dropped oldest low-priority task track=%s request=%s",
                        victim.track_id,
                        victim.request_id,
                    )
                    self._tasks.append(task)
                    self._condition.notify_all()
                    return "queued_dropped_oldest_low"
                record = {
                    "reason": "queue_full_dropped_incoming",
                    "track_id": task.track_id,
                    "request_id": task.request_id,
                    "frame_id": task.frame_id,
                }
                self._dropped.append(record)
                self._log.warning(
                    "verifier queue full: dropped incoming task track=%s request=%s",
                    task.track_id,
                    task.request_id,
                )
                return "dropped_incoming"
            self._tasks.append(task)
            self._condition.notify_all()
            return "queued"

    def _worker_loop(self) -> None:
        while True:
            with self._condition:
                while not self._tasks and not self._closed:
                    self._condition.wait()
                if not self._tasks and self._closed:
                    return
                task = self._tasks.popleft()
                self._in_flight = True
            try:
                outcome = self.router.verify(
                    task.crop,
                    detector_score=task.detector_score,
                    detector_class=task.detector_class,
                    detected_monotonic=task.detected_monotonic,
                )
            except Exception:  # noqa: BLE001 - never kill the worker thread
                self._log.exception("unexpected verifier error for track %s", task.track_id)
                outcome = VerifyOutcome(
                    verdict=Verdict.INSPECT,
                    item_type=ItemType.UNKNOWN,
                    evidence_visible="",
                    confidence=0.0,
                    reason="provider_unavailable",
                    provider_used="none",
                    model="",
                    latency_ms=0.0,
                    time_to_verdict_ms=(time.monotonic() - task.detected_monotonic) * 1000.0,
                    attempts=[{"provider": "none", "model": "", "status": "unexpected_error"}],
                )
            result = VerifyResult(
                track_id=task.track_id,
                frame_id=task.frame_id,
                timestamp=task.timestamp,
                detector_score=task.detector_score,
                detector_class=task.detector_class,
                outcome=outcome,
                request_id=task.request_id,
            )
            with self._condition:
                self._in_flight = False
                self._results.append(result)
                self._condition.notify_all()

    def poll(self) -> list[VerifyResult]:
        """Return finished results without blocking."""
        with self._condition:
            results = list(self._results)
            self._results.clear()
            return results

    def dropped(self) -> list[dict[str, Any]]:
        with self._condition:
            return list(self._dropped)

    def pending(self) -> int:
        with self._condition:
            return len(self._tasks) + (1 if self._in_flight else 0)

    def wait_idle(self, timeout: float = 5.0) -> bool:
        """Wait until the queue is empty and no task is in flight. Test helper."""
        deadline = time.monotonic() + timeout
        with self._condition:
            while self._tasks or self._in_flight:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._condition.wait(remaining)
            return True

    def close(self, timeout: float = 5.0) -> None:
        """Stop the worker after queued tasks finish (bounded wait)."""
        with self._condition:
            self._closed = True
            self._condition.notify_all()
        self._worker.join(timeout)
