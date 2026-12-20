"""H1 ablation: detector-only vs detector + verifier on held-out inspect crops.

On the held-out public manifest, items whose detector score falls in the
inspect band ``[trigger_low, trigger_high)`` are selected with quotas across
session and hazard/non-hazard strata (about 100 items). Each selected crop is
sent to the verifier once and the replies are recorded as fixtures.

Scoring uses the contract in ``sentinel.verify.scoring``: score the final
verdict when it arrives; if no usable verdict arrives, score the provisional
Tier-1 alert. The comparison is at matched recall: for each false-alarm budget
point, find the detector-only recall, then find the lowest non-hazard alert
rate with the verifier that still reaches that recall. Reports alerts per 100
non-hazard items, inspect rate, inspect yield, provisional alerts, retractions
and timeouts, with image-cluster bootstrap CIs and n.

If no provider returns a usable verdict, the report marks H1 ``untested``.
No numbers are fabricated.
"""

from __future__ import annotations

import json
import random
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from sentinel.detect.base import Detector
from sentinel.eval.manifest import DatasetManifest, verify_manifest_files
from sentinel.eval.metrics import (
    DEFAULT_BUDGET_PER,
    DEFAULT_N_BOOT,
    IOU_THRESHOLD,
    ItemScore,
    _clusters,
    minimum_resolvable_budget,
    recall_at_budget,
    score_frame_items,
)
from sentinel.schemas import BBox, Verdict
from sentinel.verify.crop import extract_crop
from sentinel.verify.fixtures import FixtureEntry
from sentinel.verify.prompt import PromptTemplate
from sentinel.verify.router import Router
from sentinel.verify.scoring import (
    ALERT_VERDICTS,
    DecisionSummary,
    VerifierDecision,
    resolve_decision,
    summarize_decisions,
)

ABLATION_SCHEMA_VERSION = 1
DEFAULT_MAX_ITEMS = 100
SELECTION_SEED = 0
LOCAL_SOURCE_LABEL = "local model, not the cloud cascade"
CLOUD_SOURCE_LABEL = "cloud cascade"
MIXED_SOURCE_LABEL = "cloud cascade with local fallback"


def verifier_source_label(used: Sequence[tuple[str, str]]) -> str:
    """Label where the recorded verdicts came from. Ollama is a local model only."""
    names = {name for name, _model in used}
    if not names:
        return "none"
    if names == {"ollama"}:
        return LOCAL_SOURCE_LABEL
    if "ollama" in names:
        return MIXED_SOURCE_LABEL
    return CLOUD_SOURCE_LABEL


@dataclass(frozen=True)
class HeldOutItem:
    """One ground-truth item with its detector score on the held-out set."""

    item_id: str
    image: str
    session: str
    cls: str
    hazard: bool
    box: tuple[float, float, float, float]
    score: float
    cluster: str

    def as_score(self) -> ItemScore:
        return ItemScore(
            item_id=self.item_id, hazard=self.hazard, score=self.score, cluster=self.cluster
        )


@dataclass(frozen=True)
class VerifierVerdict:
    """Recorded verifier state for one selected item."""

    verdict: Verdict
    reason: str
    provider: str
    model: str
    available: bool


def score_manifest_items(
    manifest: DatasetManifest,
    root: str | Path,
    detector: Detector,
    *,
    iou_threshold: float = IOU_THRESHOLD,
) -> list[HeldOutItem]:
    """Run the detector over the manifest and score every ground-truth item."""
    verify_manifest_files(manifest, root)
    base = Path(root)
    items: list[HeldOutItem] = []
    for frame_index, frame in enumerate(manifest.frames):
        image_path = base / frame.image
        with Image.open(image_path) as handle:
            image = np.asarray(handle.convert("RGB"))
        detections = detector.predict(image, frame_id=frame_index)
        scores = {
            score.item_id: score for score in score_frame_items(frame, detections, iou_threshold)
        }
        for item in frame.items:
            item_score = scores[item.item_id]
            items.append(
                HeldOutItem(
                    item_id=item.item_id,
                    image=frame.image,
                    session=frame.session,
                    cls=item.cls,
                    hazard=bool(item_score.hazard),
                    box=tuple(float(value) for value in item.box),  # type: ignore[arg-type]
                    score=float(item_score.score),
                    cluster=item_score.cluster,
                )
            )
    return items


def select_inspect_items(
    items: Sequence[HeldOutItem],
    *,
    trigger_low: float,
    trigger_high: float,
    max_items: int = DEFAULT_MAX_ITEMS,
    seed: int = SELECTION_SEED,
) -> tuple[list[HeldOutItem], dict[str, Any]]:
    """Select inspect-band items with quotas across (session, hazard) strata."""
    if max_items < 1:
        raise ValueError("max_items must be >= 1")
    if not 0.0 <= trigger_low < trigger_high <= 1.0:
        raise ValueError("trigger_low and trigger_high must satisfy 0 <= low < high <= 1")
    candidates = sorted(
        (item for item in items if trigger_low <= item.score < trigger_high),
        key=lambda item: (item.session, item.hazard, item.item_id),
    )
    strata: dict[tuple[str, bool], list[HeldOutItem]] = {}
    for item in candidates:
        strata.setdefault((item.session, item.hazard), []).append(item)
    keys = sorted(strata)
    total_candidates = len(candidates)
    target = min(max_items, total_candidates)
    quotas: dict[tuple[str, bool], int] = {key: 0 for key in keys}
    if target > 0:
        exact = {key: target * len(strata[key]) / total_candidates for key in keys}
        for key in keys:
            quotas[key] = int(exact[key])
        remaining = target - sum(quotas.values())
        order = sorted(keys, key=lambda key: (-(exact[key] - quotas[key]), key))
        for key in order[:remaining]:
            quotas[key] += 1
    rng = random.Random(seed)
    selected: list[HeldOutItem] = []
    selected_by_stratum: dict[str, int] = {}
    for key in keys:
        pool = strata[key]
        quota = quotas[key]
        chosen = rng.sample(pool, quota) if quota < len(pool) else list(pool)
        selected.extend(chosen)
        selected_by_stratum[f"{key[0]}|{'hazard' if key[1] else 'non_hazard'}"] = quota
    selected.sort(key=lambda item: item.item_id)
    info = {
        "trigger_low": trigger_low,
        "trigger_high": trigger_high,
        "max_items": max_items,
        "seed": seed,
        "n_items": len(items),
        "n_candidates_in_band": total_candidates,
        "n_selected": len(selected),
        "selected_by_stratum": selected_by_stratum,
        "n_selected_hazard": sum(1 for item in selected if item.hazard),
        "n_selected_non_hazard": sum(1 for item in selected if not item.hazard),
        "candidate_ids": [item.item_id for item in candidates],
        "selected_ids": [item.item_id for item in selected],
    }
    return selected, info


def record_verifier_verdicts(
    selected: Sequence[HeldOutItem],
    manifest: DatasetManifest,
    root: str | Path,
    router: Router,
    prompt: PromptTemplate,
    *,
    max_side_px: int = 512,
    recorded_at: str,
) -> tuple[dict[str, VerifierVerdict], list[FixtureEntry], list[dict[str, Any]]]:
    """Verify each selected crop once. Return (verdicts by item, fixtures, attempts)."""
    verify_manifest_files(manifest, root)
    base = Path(root)
    verdicts: dict[str, VerifierVerdict] = {}
    fixtures: list[FixtureEntry] = []
    attempts: list[dict[str, Any]] = []
    cached_images: dict[str, np.ndarray] = {}
    for item in selected:
        if item.image not in cached_images:
            with Image.open(base / item.image) as handle:
                cached_images[item.image] = np.asarray(handle.convert("RGB"))
        rgb = cached_images[item.image]
        x1, y1, x2, y2 = item.box
        crop = extract_crop(rgb, BBox(x1=x1, y1=y1, x2=x2, y2=y2), max_side_px=max_side_px)
        outcome = router.verify(crop, detector_score=item.score)
        usable = outcome.provider_used != "none" and outcome.reason != "provider_unavailable"
        verdicts[item.item_id] = VerifierVerdict(
            verdict=outcome.verdict,
            reason=outcome.reason,
            provider=outcome.provider_used,
            model=outcome.model,
            available=usable,
        )
        attempts.append(
            {
                "item_id": item.item_id,
                "provider_used": outcome.provider_used,
                "model": outcome.model,
                "verdict": outcome.verdict.value,
                "reason": outcome.reason,
                "usable": usable,
                "cache_hit": outcome.cache_hit,
                "attempts": outcome.attempts,
            }
        )
        if usable:
            response = outcome.raw_reply.strip()
            if not response:
                response = json.dumps(
                    {
                        "verdict": outcome.verdict.value,
                        "item_type": outcome.item_type.value,
                        "evidence_visible": outcome.evidence_visible,
                        "confidence": outcome.confidence,
                        "reason": outcome.reason,
                    }
                )
            fixtures.append(
                FixtureEntry(
                    provider=outcome.provider_used,
                    model=outcome.model,
                    recorded_at=recorded_at,
                    prompt_sha256=prompt.sha256,
                    crop_hash=crop.crop_hash,
                    response=response,
                    schema_valid=True,
                    repair=False,
                    crop_id=item.item_id,
                )
            )
    return verdicts, fixtures, attempts


def _verdict_for(
    item: HeldOutItem, verdicts: dict[str, VerifierVerdict] | None
) -> tuple[Verdict | None, str]:
    if verdicts is None:
        return None, ""
    entry = verdicts.get(item.item_id)
    if entry is None or not entry.available:
        return None, "no_verdict_within_timeout"
    return entry.verdict, entry.reason


def _decision_at(
    item: HeldOutItem,
    verdicts: dict[str, VerifierVerdict] | None,
    *,
    threshold: float,
    trigger_low: float,
    trigger_high: float,
    alert_verdicts: Collection[Verdict] = ALERT_VERDICTS,
) -> VerifierDecision:
    verdict, reason = _verdict_for(item, verdicts)
    return resolve_decision(
        detector_score=item.score,
        alert_threshold=threshold,
        trigger_low=trigger_low,
        trigger_high=trigger_high,
        verifier_verdict=verdict,
        verifier_reason=reason,
        alert_verdicts=alert_verdicts,
    )


def _detector_only_at(items: Sequence[HeldOutItem], threshold: float) -> tuple[int, int]:
    """Return (hazard alerts, non-hazard alerts) for detector-only at threshold."""
    hazard_alerts = sum(1 for item in items if item.hazard and item.score > threshold)
    non_hazard_alerts = sum(1 for item in items if not item.hazard and item.score > threshold)
    return hazard_alerts, non_hazard_alerts


def _with_verifier_at(
    items: Sequence[HeldOutItem],
    verdicts: dict[str, VerifierVerdict] | None,
    *,
    threshold: float,
    trigger_low: float,
    trigger_high: float,
) -> dict[str, Any]:
    hazard_alerts = 0
    non_hazard_alerts = 0
    inspect_count = 0
    inspect_hazard = 0
    decisions: list[VerifierDecision] = []
    for item in items:
        decision = _decision_at(
            item,
            verdicts,
            threshold=threshold,
            trigger_low=trigger_low,
            trigger_high=trigger_high,
        )
        decisions.append(decision)
        if decision.alert:
            if item.hazard:
                hazard_alerts += 1
            else:
                non_hazard_alerts += 1
        is_inspect = decision.in_inspect_band and (
            decision.state == "timeout"
            or (decision.state == "final" and decision.verdict is Verdict.INSPECT)
        )
        if is_inspect:
            inspect_count += 1
            if item.hazard:
                inspect_hazard += 1
    summary: DecisionSummary = summarize_decisions(decisions)
    return {
        "hazard_alerts": hazard_alerts,
        "non_hazard_alerts": non_hazard_alerts,
        "inspect_count": inspect_count,
        "inspect_hazard": inspect_hazard,
        "provisional_alerts": summary.provisional_alerts,
        "retractions": summary.retractions,
        "timeouts": summary.timeouts,
    }


def _candidate_thresholds(items: Sequence[HeldOutItem]) -> list[float]:
    values = {float(item.score) for item in items}
    values.add(1.0)
    return sorted(values, reverse=True)


def run_ablation(
    items: Sequence[HeldOutItem],
    *,
    verdicts: dict[str, VerifierVerdict],
    trigger_low: float,
    trigger_high: float,
    budgets: Sequence[float],
    budget_per: int = DEFAULT_BUDGET_PER,
    n_boot: int = DEFAULT_N_BOOT,
    seed: int = 0,
) -> dict[str, Any]:
    """Compare detector-only and detector+verifier at matched recall."""
    usable = [entry for entry in verdicts.values() if entry.available]
    if not usable:
        return {"status": "untested", "reason": "no usable verifier verdict", "budgets": {}}
    n_hazards = sum(1 for item in items if item.hazard)
    n_non_hazards = len(items) - n_hazards
    if n_hazards == 0 or n_non_hazards == 0:
        return {
            "status": "untested",
            "reason": "need at least one hazard item and one non-hazard item",
            "budgets": {},
        }
    min_budget = minimum_resolvable_budget(n_non_hazards, budget_per)
    score_items = [item.as_score() for item in items]
    clusters = _clusters(score_items)
    thresholds = _candidate_thresholds(items)
    warnings: list[str] = []
    budget_results: dict[str, Any] = {}
    for budget in budgets:
        base = recall_at_budget(score_items, budget, per=budget_per, n_boot=n_boot, seed=seed)
        if not base.available:
            continue
        target_recall = float(base.value or 0.0)
        threshold_d = float(base.threshold or 0.0)
        d_hazards, d_non_hazards = _detector_only_at(items, threshold_d)
        d_false_rate = d_non_hazards / n_non_hazards * 100.0
        # Match detector-only recall with the verifier at the lowest false-alert rate.
        best: dict[str, Any] | None = None
        reachable = False
        for threshold in thresholds:
            candidate = _with_verifier_at(
                items,
                verdicts,
                threshold=threshold,
                trigger_low=trigger_low,
                trigger_high=trigger_high,
            )
            recall = candidate["hazard_alerts"] / n_hazards
            if recall + 1e-12 < target_recall:
                continue
            reachable = True
            false_rate = candidate["non_hazard_alerts"] / n_non_hazards * 100.0
            if best is None:
                best = {
                    "threshold": threshold,
                    "recall": recall,
                    "false_rate": false_rate,
                    **candidate,
                }
            else:
                best_recall = float(best["recall"])
                # Prefer lower false-alert rate, then higher recall, then higher threshold.
                if (false_rate, -recall, -threshold) < (
                    float(best["false_rate"]),
                    -best_recall,
                    -float(best["threshold"]),
                ):
                    best = {
                        "threshold": threshold,
                        "recall": recall,
                        "false_rate": false_rate,
                        **candidate,
                    }
        if not reachable or best is None:
            warnings.append(
                f"budget {budget:g}: detector+verifier cannot reach detector-only recall "
                f"{target_recall:.3f}"
            )
            best = None
        entry: dict[str, Any] = {
            "detector_only": {
                "recall": target_recall,
                "ci_low": base.ci_low,
                "ci_high": base.ci_high,
                "threshold": threshold_d,
                "false_alerts": d_non_hazards,
                "alerts_per_100_non_hazard": d_false_rate,
                "n_hazard": n_hazards,
                "n_non_hazard": n_non_hazards,
                "allowed_alerts": base.allowed_alerts,
                "below_resolution": base.below_resolution,
            },
            "with_verifier": None,
        }
        if best is not None:
            threshold_v = float(best["threshold"])
            inspect_rate = best["inspect_count"] / len(items)
            inspect_yield = (
                best["inspect_hazard"] / best["inspect_count"] if best["inspect_count"] else None
            )
            ci = _ablation_cis(
                items,
                verdicts,
                threshold_d=threshold_d,
                threshold_v=threshold_v,
                trigger_low=trigger_low,
                trigger_high=trigger_high,
                clusters=clusters,
                n_boot=n_boot,
                seed=seed,
            )
            entry["with_verifier"] = {
                "matched_recall": True,
                "target_recall": target_recall,
                "recall": float(best["recall"]),
                "recall_ci_low": ci["recall"][0],
                "recall_ci_high": ci["recall"][1],
                "threshold": threshold_v,
                "false_alerts": best["non_hazard_alerts"],
                "alerts_per_100_non_hazard": float(best["false_rate"]),
                "alerts_ci_low": ci["false_rate"][0],
                "alerts_ci_high": ci["false_rate"][1],
                "inspect_rate": inspect_rate,
                "inspect_rate_ci_low": ci["inspect_rate"][0],
                "inspect_rate_ci_high": ci["inspect_rate"][1],
                "inspect_yield": inspect_yield,
                "inspect_yield_ci_low": ci["inspect_yield"][0],
                "inspect_yield_ci_high": ci["inspect_yield"][1],
                "provisional_alerts": best["provisional_alerts"],
                "retractions": best["retractions"],
                "timeouts": best["timeouts"],
                "n_hazard": n_hazards,
                "n_non_hazard": n_non_hazards,
                "n_items": len(items),
            }
        budget_results[f"{budget:g}"] = entry
    return {
        "status": "ok",
        "n_hazards": n_hazards,
        "n_non_hazards": n_non_hazards,
        "min_resolvable_budget": min_budget,
        "budgets": budget_results,
        "warnings": warnings,
        "ci_method": "image-cluster bootstrap at the full-sample operating thresholds",
    }


def _ablation_cis(
    items: Sequence[HeldOutItem],
    verdicts: dict[str, VerifierVerdict],
    *,
    threshold_d: float,
    threshold_v: float,
    trigger_low: float,
    trigger_high: float,
    clusters: list[tuple[np.ndarray, np.ndarray]],
    n_boot: int,
    seed: int,
) -> dict[str, tuple[float | None, float | None]]:
    del clusters  # resampling uses the item clusters below
    by_cluster: dict[str, list[HeldOutItem]] = {}
    for item in items:
        by_cluster.setdefault(item.cluster, []).append(item)
    cluster_items = list(by_cluster.values())
    n_clusters = len(cluster_items)
    if n_clusters == 0 or n_boot < 1:
        empty: tuple[float | None, float | None] = (None, None)
        return {
            "recall": empty,
            "false_rate": empty,
            "inspect_rate": empty,
            "inspect_yield": empty,
        }
    rng = np.random.default_rng(seed)
    keys = ["recall", "false_rate", "inspect_rate", "inspect_yield"]
    samples: dict[str, list[float]] = {key: [] for key in keys}
    for _ in range(n_boot):
        picks = rng.integers(0, n_clusters, size=n_clusters)
        sample = [item for index in picks for item in cluster_items[int(index)]]
        n_haz = sum(1 for item in sample if item.hazard)
        n_non = len(sample) - n_haz
        if n_haz == 0 or n_non == 0:
            continue
        hazard_alerts, non_hazard_alerts = _detector_only_at(sample, threshold_d)
        del hazard_alerts
        result = _with_verifier_at(
            sample,
            verdicts,
            threshold=threshold_v,
            trigger_low=trigger_low,
            trigger_high=trigger_high,
        )
        samples["recall"].append(result["hazard_alerts"] / n_haz)
        samples["false_rate"].append(result["non_hazard_alerts"] / n_non * 100.0)
        samples["inspect_rate"].append(result["inspect_count"] / len(sample))
        yield_value = (
            result["inspect_hazard"] / result["inspect_count"]
            if result["inspect_count"]
            else np.nan
        )
        samples["inspect_yield"].append(float(yield_value))
    out: dict[str, tuple[float | None, float | None]] = {}
    for key in keys:
        values = np.asarray(samples[key], dtype=float)
        values = values[~np.isnan(values)]
        if values.size == 0:
            out[key] = (None, None)
        else:
            low, high = np.percentile(values, [2.5, 97.5])
            out[key] = (float(low), float(high))
    return out


def markdown_summary(report: dict[str, Any]) -> str:
    """Short Markdown summary of an ablation report. All numbers come from the report."""
    lines = ["# H1 ablation: detector-only vs detector + verifier", ""]
    lines.append(f"- Status: `{report.get('status', 'unknown')}`")
    if report.get("reason"):
        lines.append(f"- Reason: {report['reason']}")
    dataset = report.get("dataset") or {}
    if dataset:
        lines.append(f"- Dataset: {dataset.get('name', '?')} (held-out public external proxy)")
    provider = report.get("provider") or {}
    if provider.get("used"):
        used_text = ", ".join(
            f"{item.get('provider')} / {item.get('model')}" for item in provider["used"]
        )
        lines.append(f"- Verifier source: {provider.get('source', 'unknown')} ({used_text})")
        if provider.get("source") == LOCAL_SOURCE_LABEL:
            lines.append(
                "- Local-model caveat: fixtures record a local model, not the cloud cascade. "
                "These numbers do not measure the cloud pipeline."
            )
    lines.append(
        "- Scoring rule: score the final verdict; if no usable verdict arrives within "
        "`verify.verdict_timeout_s`, score the provisional Tier-1 alert. Provisional "
        "alerts, retractions and timeouts are reported separately."
    )
    selection = report.get("selection")
    if selection:
        lines.append(
            f"- Inspect-band selection: {selection.get('n_selected')} of "
            f"{selection.get('n_candidates_in_band')} band items "
            f"({selection.get('n_selected_hazard')} hazard, "
            f"{selection.get('n_selected_non_hazard')} non-hazard), band "
            f"[{selection.get('trigger_low')}, {selection.get('trigger_high')})"
        )
    if report.get("status") != "ok":
        lines += [
            "",
            "H1 is untested. No verifier verdicts were recorded, so no ablation numbers "
            "are reported and none are fabricated.",
            "",
        ]
        return "\n".join(lines)
    counts = report.get("n") or {}
    lines += [
        f"- n: {counts.get('items')} items ({counts.get('hazard_items')} hazard, "
        f"{counts.get('non_hazard_items')} non-hazard), {counts.get('frames')} frames",
        f"- Budget unit: alerts per {report.get('budget_per', 100)} non-hazard items; "
        f"minimum resolvable budget: {report.get('min_resolvable_budget')}",
        f"- CIs: {report.get('ci_method')} ({report.get('n_boot')} resamples, seed "
        f"{report.get('seed')})",
        "",
        "| budget | policy | recall | 95% CI | threshold | alerts per 100 non-hazard | "
        "95% CI | inspect rate | inspect yield | provisional alerts | retractions | "
        "timeouts |",
        "| ---: | --- | ---: | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |",
    ]

    def fmt(value: Any, digits: int = 3) -> str:
        if value is None:
            return "n/a"
        if isinstance(value, float):
            return f"{value:.{digits}f}"
        return str(value)

    for budget, entry in (report.get("budgets") or {}).items():
        base = entry["detector_only"]
        lines.append(
            f"| {budget} | detector only | {fmt(base['recall'])} | "
            f"{fmt(base['ci_low'])} to {fmt(base['ci_high'])} | {fmt(base['threshold'])} | "
            f"{fmt(base['alerts_per_100_non_hazard'], 2)} | n/a | n/a | n/a | n/a | n/a | n/a |"
        )
        verifier = entry.get("with_verifier")
        if verifier is None:
            lines.append(
                f"| {budget} | detector + verifier | not reachable | n/a | n/a | n/a | n/a | "
                "n/a | n/a | n/a | n/a | n/a |"
            )
            continue
        lines.append(
            f"| {budget} | detector + verifier | {fmt(verifier['recall'])} | "
            f"{fmt(verifier['recall_ci_low'])} to {fmt(verifier['recall_ci_high'])} | "
            f"{fmt(verifier['threshold'])} | {fmt(verifier['alerts_per_100_non_hazard'], 2)} | "
            f"{fmt(verifier['alerts_ci_low'], 2)} to {fmt(verifier['alerts_ci_high'], 2)} | "
            f"{fmt(verifier['inspect_rate'])} | {fmt(verifier['inspect_yield'])} | "
            f"{verifier['provisional_alerts']} | {verifier['retractions']} | "
            f"{verifier['timeouts']} |"
        )
    if report.get("warnings"):
        lines += ["", "## Warnings", ""]
        lines += [f"- {warning}" for warning in report["warnings"]]
    lines.append("")
    return "\n".join(lines)


def untested_report(
    *,
    manifest_name: str,
    reason: str,
    dataset_notes: str | None = None,
) -> dict[str, Any]:
    """Build an honest untested H1 report (no numbers)."""
    return {
        "schema_version": ABLATION_SCHEMA_VERSION,
        "kind": "h1_ablation",
        "status": "untested",
        "reason": reason,
        "dataset": {"name": manifest_name, "notes": dataset_notes},
        "budgets": {},
        "warnings": [],
    }


__all__ = [
    "ABLATION_SCHEMA_VERSION",
    "CLOUD_SOURCE_LABEL",
    "DEFAULT_MAX_ITEMS",
    "LOCAL_SOURCE_LABEL",
    "MIXED_SOURCE_LABEL",
    "HeldOutItem",
    "VerifierVerdict",
    "markdown_summary",
    "record_verifier_verdicts",
    "run_ablation",
    "score_manifest_items",
    "select_inspect_items",
    "untested_report",
    "verifier_source_label",
]
