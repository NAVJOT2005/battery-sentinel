"""CI gate on committed files (reports, fixtures and smoke-set hashes).

CI does not re-run the detector: weights are gitignored and torch is not
installed in CI. Run ``sentinel eval run`` locally and pass the new report as
``--candidate`` to check a model change.

Checks:
1. Recall at the default false-alarm budget must not drop more than 3 points
   (0.03) against the committed baseline ``eval/baselines/main.json``.
2. Verifier schema validity on the recorded fixtures must be 100%.
3. The frozen synthetic smoke set must be intact: marked synthetic,
   eval_allowed false, and every frame SHA-256 must match the manifest.

The gate reads committed JSON and fixture files only. It makes no live calls
and needs no model weights.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from sentinel.eval.manifest import sha256_file
from sentinel.verify.fixtures import load_fixtures
from sentinel.verify.parse import SchemaError, parse_verifier_output

DEFAULT_DROP_LIMIT = 0.03
DEFAULT_BUDGET_KEY = "5"  # policy.false_alarm_budget: alerts per 100 non-hazard items
DEFAULT_FIXTURE_GLOB = "eval/fixtures/verify/*.jsonl"
DEFAULT_SMOKE_DIR = "samples/smoke"


@dataclass(frozen=True)
class GateCheck:
    name: str
    passed: bool
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "passed": self.passed, "detail": self.detail}


@dataclass(frozen=True)
class GateResult:
    passed: bool
    checks: list[GateCheck] = field(default_factory=list)
    failures: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "checks": [check.to_dict() for check in self.checks],
            "failures": list(self.failures),
        }


def _recall_at_budget(report: dict[str, Any], budget_key: str) -> tuple[float | None, str]:
    metrics = report.get("metrics") or {}
    budgets = metrics.get("recall_at_budget") or {}
    if budget_key not in budgets:
        return None, f"budget {budget_key} is missing from the report"
    entry = budgets[budget_key]
    if not isinstance(entry, dict) or not entry.get("available", False):
        return None, f"recall at budget {budget_key} is not available"
    value = entry.get("value")
    if value is None:
        return None, f"recall at budget {budget_key} is null"
    return float(value), ""


def gate_recall(
    baseline_report: dict[str, Any],
    candidate_report: dict[str, Any],
    *,
    budget_key: str = DEFAULT_BUDGET_KEY,
    drop_limit: float = DEFAULT_DROP_LIMIT,
) -> GateCheck:
    """Fail when recall at ``budget_key`` drops more than ``drop_limit`` vs baseline."""
    base_value, base_error = _recall_at_budget(baseline_report, budget_key)
    if base_value is None:
        return GateCheck(
            name="recall_gate",
            passed=False,
            detail=f"baseline: {base_error}",
        )
    cand_value, cand_error = _recall_at_budget(candidate_report, budget_key)
    if cand_value is None:
        return GateCheck(
            name="recall_gate",
            passed=False,
            detail=f"candidate: {cand_error}",
        )
    drop = base_value - cand_value
    passed = drop <= drop_limit + 1e-12
    detail = (
        f"budget {budget_key}: baseline {base_value:.4f}, candidate {cand_value:.4f}, "
        f"drop {drop:+.4f} ({'allowed' if passed else 'exceeds'} limit {drop_limit:.2f})"
    )
    return GateCheck(name="recall_gate", passed=passed, detail=detail)


def gate_schema_validity(fixture_paths: Sequence[str | Path]) -> GateCheck:
    """Fail when any recorded fixture reply is schema-invalid or there are no fixtures."""
    total = 0
    valid = 0
    problems: list[str] = []
    for raw_path in fixture_paths:
        path = Path(raw_path)
        if not path.is_file():
            problems.append(f"{path}: missing fixture file")
            continue
        try:
            entries = load_fixtures(path)
        except ValueError as exc:
            problems.append(f"{path}: {exc}")
            continue
        for entry in entries:
            total += 1
            try:
                parse_verifier_output(entry.response)
            except SchemaError as exc:
                problems.append(f"{path}: crop {entry.crop_id or '?'}: {exc}")
                continue
            if entry.schema_valid:
                valid += 1
            else:
                problems.append(f"{path}: crop {entry.crop_id or '?'}: recorded schema_valid=false")
    rate = valid / total if total else 0.0
    passed = total > 0 and valid == total and not problems
    detail = f"{valid}/{total} fixture entries schema-valid (rate {rate:.3f}; need 100%)"
    if problems:
        detail += "; " + "; ".join(problems[:3])
    return GateCheck(name="fixture_schema_validity", passed=passed, detail=detail)


def gate_smoke_set(smoke_dir: str | Path = DEFAULT_SMOKE_DIR) -> GateCheck:
    """Fail when the frozen synthetic smoke set changes or loses a flag."""
    directory = Path(smoke_dir)
    manifest_path = directory / "manifest.json"
    if not manifest_path.is_file():
        return GateCheck(
            name="smoke_set", passed=False, detail=f"missing smoke manifest: {manifest_path}"
        )
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        return GateCheck(name="smoke_set", passed=False, detail=f"bad smoke manifest: {exc}")
    problems: list[str] = []
    if manifest.get("synthetic") is not True:
        problems.append("synthetic flag is not true")
    if manifest.get("eval_allowed") is not False:
        problems.append("eval_allowed flag is not false")
    frames = manifest.get("frames") or []
    if manifest.get("count") != len(frames):
        problems.append("count does not match frames")
    if len(frames) != 50:
        problems.append(f"expected 50 frames, got {len(frames)}")
    checked = 0
    for frame in frames:
        name = frame.get("image")
        expected = frame.get("sha256")
        if not name or not expected:
            problems.append("frame entry without image or sha256")
            continue
        image_path = directory / name
        if not image_path.is_file():
            problems.append(f"missing frame: {name}")
            continue
        if sha256_file(image_path) != expected:
            problems.append(f"hash mismatch: {name}")
            continue
        checked += 1
    passed = not problems and checked == len(frames) == 50
    detail = f"{checked}/{len(frames)} smoke frames match hashes and synthetic flags"
    if problems:
        detail += "; " + "; ".join(problems[:3])
    return GateCheck(name="smoke_set", passed=passed, detail=detail)


def run_gate(
    baseline: str | Path,
    candidate: str | Path,
    *,
    fixtures: Sequence[str | Path] | None = None,
    smoke_dir: str | Path = DEFAULT_SMOKE_DIR,
    budget_key: str = DEFAULT_BUDGET_KEY,
    drop_limit: float = DEFAULT_DROP_LIMIT,
) -> GateResult:
    """Run all gate checks on committed files. No network, no model."""
    checks: list[GateCheck] = []
    base_path = Path(baseline)
    cand_path = Path(candidate)
    if not base_path.is_file() or not cand_path.is_file():
        missing = [str(p) for p in (base_path, cand_path) if not p.is_file()]
        check = GateCheck(name="recall_gate", passed=False, detail=f"missing report: {missing}")
    else:
        baseline_report = json.loads(base_path.read_text(encoding="utf-8"))
        candidate_report = json.loads(cand_path.read_text(encoding="utf-8"))
        check = gate_recall(
            baseline_report, candidate_report, budget_key=budget_key, drop_limit=drop_limit
        )
    checks.append(check)
    if fixtures is None:
        fixture_paths = sorted(Path(".").glob(DEFAULT_FIXTURE_GLOB))
    else:
        fixture_paths = [Path(path) for path in fixtures]
    checks.append(gate_schema_validity(fixture_paths))
    checks.append(gate_smoke_set(smoke_dir))
    failures = [f"{item.name}: {item.detail}" for item in checks if not item.passed]
    return GateResult(passed=not failures, checks=checks, failures=failures)


__all__ = [
    "DEFAULT_BUDGET_KEY",
    "DEFAULT_DROP_LIMIT",
    "GateCheck",
    "GateResult",
    "gate_recall",
    "gate_schema_validity",
    "gate_smoke_set",
    "run_gate",
]
