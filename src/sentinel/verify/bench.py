"""Provider bench: latency, time-to-verdict, schema validity and error rates.

The bench sends the same fixed crops to every configured provider. Crops come
from the public external dataset (battery boxes) plus phone photos in
``samples/bench_own/`` when present. It reports latency and schema validity
only. It never reports accuracy from proxy or synthetic crops.
"""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from sentinel.verify.crop import Crop, crop_from_image, extract_crop
from sentinel.verify.fixtures import FixtureEntry
from sentinel.verify.parse import SchemaError, parse_verifier_output
from sentinel.verify.prompt import PromptTemplate
from sentinel.verify.providers import (
    PromptRequest,
    ProviderClient,
    ProviderError,
    ProviderHttpError,
    ProviderRateLimited,
    ProviderTimeout,
)
from sentinel.verify.router import REPAIR_NOTE, TokenBucket

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
MIN_BENCH_CALLS = 30  # below this, p95 latency is not meaningful


@dataclass(frozen=True)
class BenchCrop:
    crop_id: str
    source: str  # "public_external" or "own_photo"
    crop: Crop


def percentile(values: Sequence[float], q: float) -> float | None:
    """Nearest-rank percentile. Returns None for an empty sequence."""
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, math.ceil(q * len(ordered)))
    return ordered[min(rank, len(ordered)) - 1]


def select_bench_crops(
    public_manifest: str | Path | None,
    data_root: str | Path,
    own_dir: str | Path,
    *,
    public_limit: int | None = None,
    own_limit: int = 15,
    min_calls: int = MIN_BENCH_CALLS,
    max_side_px: int = 512,
) -> tuple[list[BenchCrop], dict[str, Any]]:
    """Pick fixed crops: own phone photos when present, then public battery crops.

    The bench needs at least ``min_calls`` crops per provider. Own photos are
    used first (up to ``own_limit``); public hazard crops fill the rest up to
    ``min_calls``. ``public_limit`` caps public crops when given.
    """
    from sentinel.eval.manifest import load_manifest

    crops: list[BenchCrop] = []
    notes: list[str] = []
    public_count = 0
    own_count = 0

    own_path = Path(own_dir)
    if own_path.is_dir():
        own_images = sorted(
            path
            for path in own_path.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        )
        if len(own_images) > own_limit:
            notes.append(f"own photos limited to first {own_limit} of {len(own_images)}")
        for path in own_images[:own_limit]:
            with Image.open(path) as handle:
                rgb = np.asarray(handle.convert("RGB"))
            crop = crop_from_image(rgb, max_side_px=max_side_px)
            crops.append(BenchCrop(crop_id=f"own:{path.name}", source="own_photo", crop=crop))
            own_count += 1
        if own_count == 0:
            notes.append("own photo folder has no images: 0 own crops")
    else:
        notes.append(f"own photo folder missing ({own_path}): 0 own crops")

    needed_public = max(0, min_calls - own_count)
    if public_limit is not None:
        needed_public = min(needed_public, public_limit) if own_count else public_limit
    if public_manifest is not None and Path(public_manifest).is_file():
        manifest = load_manifest(public_manifest)
        base = Path(data_root)
        for frame in manifest.frames:
            if public_count >= needed_public:
                break
            image_path = base / frame.image
            if not image_path.is_file():
                raise FileNotFoundError(f"public bench image missing: {image_path}")
            items = [item for item in frame.items if item.cls != "lookalike"]
            if not items:
                continue
            with Image.open(image_path) as handle:
                rgb = np.asarray(handle.convert("RGB"))
            for item in items:
                if public_count >= needed_public:
                    break
                x1, y1, x2, y2 = item.box
                from sentinel.schemas import BBox

                crop = extract_crop(rgb, BBox(x1=x1, y1=y1, x2=x2, y2=y2), max_side_px=max_side_px)
                crops.append(
                    BenchCrop(
                        crop_id=f"public:{frame.image}:{item.item_id}",
                        source="public_external",
                        crop=crop,
                    )
                )
                public_count += 1
        if public_count == 0 and needed_public > 0:
            notes.append("public manifest yielded no hazard crops")
    elif needed_public > 0:
        notes.append("public manifest not found: 0 public crops")

    total = len(crops)
    if total < min_calls:
        notes.append(
            f"only {total} crops available: the bench requires at least "
            f"{min_calls} calls per provider"
        )
    summary = {
        "public_external": public_count,
        "own_photos": own_count,
        "total": total,
        "min_calls": min_calls,
        "meets_min_calls": total >= min_calls,
        "own_dir": own_path.as_posix(),
        "public_manifest": str(public_manifest) if public_manifest is not None else None,
        "notes": notes,
        "crop_ids": [bench_crop.crop_id for bench_crop in crops],
    }
    return crops, summary


def _empty_row(name: str, model: str | None, status: str, note: str) -> dict[str, Any]:
    return {
        "name": name,
        "model": model,
        "status": status,
        "note": note,
        "routable": False,
        "timeout_s": None,
        "rpm": None,
        "n_crops": 0,
        "n_attempted": 0,
        "n_responses": 0,
        "min_calls_required": MIN_BENCH_CALLS,
        "p95_meaningful": False,
        "p95_warning": None,
        "latency_ms_p50": None,
        "latency_ms_p95": None,
        "time_to_verdict_ms_p50": None,
        "time_to_verdict_ms_p95": None,
        "schema_valid": 0,
        "schema_valid_rate": None,
        "final_schema_valid": 0,
        "final_schema_valid_rate": None,
        "error_rate": None,
        "rate_limited_429_rate": None,
        "errors": {
            "timeout": 0,
            "rate_limited": 0,
            "http_error": 0,
            "schema_invalid": 0,
            "other": 0,
        },
        "repair_retries": 0,
        "repaired_valid": 0,
    }


def _run_one_provider(
    client: ProviderClient,
    crops: Sequence[BenchCrop],
    prompt: PromptTemplate,
    *,
    retries: int,
    timestamp: str,
    clock: Any,
    sleep: Any,
    entries: list[FixtureEntry],
    min_calls: int = MIN_BENCH_CALLS,
) -> dict[str, Any]:
    row = _empty_row(client.name, client.model, "ok", "")
    row["timeout_s"] = client.timeout_s
    row["rpm"] = client.rpm
    row["n_crops"] = len(crops)
    row["min_calls_required"] = min_calls
    errors = row["errors"]
    bucket = TokenBucket(client.rpm, clock=clock)
    latencies: list[float] = []
    ttvs: list[float] = []
    auth_error = False
    attempted = 0
    responses = 0
    valid_first = 0
    valid_final = 0
    rate_limited = 0

    def _record(crop: BenchCrop, text: str, *, schema_valid: bool, repair: bool) -> None:
        entries.append(
            FixtureEntry(
                provider=client.name,
                model=client.model,
                recorded_at=timestamp,
                prompt_sha256=prompt.sha256,
                crop_hash=crop.crop.crop_hash,
                response=text,
                schema_valid=schema_valid,
                repair=repair,
                crop_id=crop.crop_id,
            )
        )

    for bench_crop in crops:
        if auth_error:
            break
        wait = bucket.wait_time_s()
        if wait > 0:
            sleep(wait)
        bucket.try_take()
        attempted += 1
        detected_at = clock()
        request = PromptRequest(
            prompt_text=prompt.text,
            image_png=bench_crop.crop.png_bytes,
            crop_hash=bench_crop.crop.crop_hash,
            prompt_sha256=prompt.sha256,
        )
        first_started = clock()
        try:
            text = client.complete(request)
        except ProviderRateLimited:
            errors["rate_limited"] += 1
            rate_limited += 1
            continue
        except ProviderTimeout:
            errors["timeout"] += 1
            continue
        except ProviderHttpError as exc:
            errors["http_error"] += 1
            if exc.status_code in (401, 403):
                auth_error = True
                break
            continue
        except ProviderError:
            errors["other"] += 1
            continue
        first_latency_ms = (clock() - first_started) * 1000.0
        latencies.append(first_latency_ms)
        responses += 1
        first_valid = False
        final_valid = False
        try:
            parse_verifier_output(text)
            first_valid = True
            final_valid = True
        except SchemaError:
            errors["schema_invalid"] += 1
        _record(bench_crop, text, schema_valid=first_valid, repair=False)
        if first_valid:
            valid_first += 1
        if not first_valid and retries >= 1:
            row["repair_retries"] += 1
            repair_request = PromptRequest(
                prompt_text=prompt.text,
                image_png=bench_crop.crop.png_bytes,
                crop_hash=bench_crop.crop.crop_hash,
                prompt_sha256=prompt.sha256,
                repair_note=REPAIR_NOTE,
            )
            try:
                repair_text = client.complete(repair_request)
            except ProviderRateLimited:
                errors["rate_limited"] += 1
                rate_limited += 1
                repair_text = None
            except ProviderTimeout:
                errors["timeout"] += 1
                repair_text = None
            except ProviderHttpError:
                errors["http_error"] += 1
                repair_text = None
            except ProviderError:
                errors["other"] += 1
                repair_text = None
            if repair_text is not None:
                try:
                    parse_verifier_output(repair_text)
                    final_valid = True
                    row["repaired_valid"] += 1
                except SchemaError:
                    pass
                _record(bench_crop, repair_text, schema_valid=final_valid, repair=True)
        if final_valid:
            valid_final += 1
            ttvs.append((clock() - detected_at) * 1000.0)

    error_count = sum(int(value) for value in errors.values())
    row["n_attempted"] = attempted
    row["n_responses"] = responses
    row["latency_ms_p50"] = percentile(latencies, 0.50)
    row["latency_ms_p95"] = percentile(latencies, 0.95)
    row["time_to_verdict_ms_p50"] = percentile(ttvs, 0.50)
    row["time_to_verdict_ms_p95"] = percentile(ttvs, 0.95)
    row["schema_valid"] = valid_first
    row["final_schema_valid"] = valid_final
    if responses:
        row["schema_valid_rate"] = round(valid_first / responses, 4)
        row["final_schema_valid_rate"] = round(valid_final / responses, 4)
    if attempted:
        row["error_rate"] = round(error_count / attempted, 4)
        row["rate_limited_429_rate"] = round(rate_limited / attempted, 4)
    for key in (
        "latency_ms_p50",
        "latency_ms_p95",
        "time_to_verdict_ms_p50",
        "time_to_verdict_ms_p95",
    ):
        if row[key] is not None:
            row[key] = round(float(row[key]), 1)

    if auth_error:
        row["status"] = "auth_error"
        row["note"] = "HTTP 401/403: check the API key for this provider"
    elif responses == 0 and attempted > 0:
        if errors["http_error"] or errors["other"] or errors["timeout"]:
            row["status"] = "unreachable"
            row["note"] = (
                "no response: check the host and network, or that Ollama is running "
                "with the model pulled"
            )
        elif errors["rate_limited"]:
            row["status"] = "rate_limited"
            row["note"] = "HTTP 429 on every crop"
        else:
            row["status"] = "no_response"
            row["note"] = "no response from provider"
    elif responses > 0 and valid_final == 0:
        row["status"] = "invalid_output"
        row["note"] = "no reply passed the schema, even after one repair retry"
    row["routable"] = row["status"] == "ok"
    row["p95_meaningful"] = responses >= min_calls
    if responses < min_calls:
        row["p95_warning"] = f"n={responses} is below {min_calls}: p95 latency is not meaningful"
    return row


def run_bench(
    clients: Sequence[ProviderClient],
    skipped: Sequence[dict[str, str]],
    crops: Sequence[BenchCrop],
    prompt: PromptTemplate,
    *,
    retries: int = 1,
    recorded_at: str | None = None,
    clock: Any = None,
    sleep: Any = None,
    min_calls: int = MIN_BENCH_CALLS,
) -> tuple[dict[str, Any], list[FixtureEntry]]:
    """Run the bench against all configured clients. Returns (report, fixtures)."""
    if len(crops) < min_calls:
        raise ValueError(
            f"bench needs at least {min_calls} crops (calls per provider); got {len(crops)}"
        )
    active_clock = time.perf_counter if clock is None else clock
    active_sleep = time.sleep if sleep is None else sleep
    timestamp = (
        recorded_at if recorded_at is not None else datetime.now(UTC).isoformat(timespec="seconds")
    )
    entries: list[FixtureEntry] = []
    rows: list[dict[str, Any]] = []
    for item in skipped:
        row = _empty_row(str(item["name"]), None, "not_configured", str(item["reason"]))
        row["min_calls_required"] = min_calls
        row["p95_warning"] = f"n=0 is below {min_calls}: p95 latency is not meaningful"
        rows.append(row)
    for client in clients:
        rows.append(
            _run_one_provider(
                client,
                crops,
                prompt,
                retries=retries,
                timestamp=timestamp,
                clock=active_clock,
                sleep=active_sleep,
                entries=entries,
                min_calls=min_calls,
            )
        )
    warnings = [f"{row['name']}: {row['p95_warning']}" for row in rows if row.get("p95_warning")]
    report: dict[str, Any] = {
        "schema_version": 2,
        "kind": "bench_providers",
        "recorded_at": timestamp,
        "prompt_version": prompt.version,
        "prompt_sha256": prompt.sha256,
        "note": (
            "Latency, time-to-verdict and schema validity only. No accuracy numbers: "
            "public proxy crops and phone photos are not an accuracy evaluation."
        ),
        "min_calls_required": min_calls,
        "routing_note": (
            "Rows with routable=false (not_configured or failing status) are skipped by "
            "the router: not configured providers are not built, failing providers fail over."
        ),
        "warnings": warnings,
        "providers": rows,
    }
    return report, entries


def bench_to_markdown(report: dict[str, Any], crops_summary: dict[str, Any] | None = None) -> str:
    lines = [
        "# Provider bench report",
        "",
        f"- Recorded at: {report['recorded_at']}",
        f"- Prompt: `{report['prompt_version']}` (sha256 `{report['prompt_sha256'][:12]}...`)",
    ]
    if crops_summary is not None:
        lines.append(
            f"- Crops: {crops_summary.get('public_external', 0)} public external, "
            f"{crops_summary.get('own_photos', 0)} own phone photos"
        )
        for note in crops_summary.get("notes") or []:
            lines.append(f"- Crop note: {note}")
    min_calls = report.get("min_calls_required", MIN_BENCH_CALLS)
    lines += [
        f"- Note: {report['note']}",
        f"- Minimum calls per provider: {min_calls}. n is printed beside every latency; "
        f"when n < {min_calls}, p95 is not meaningful.",
        "",
        "| provider | model | status | routable | n | latency p50 ms | latency p95 ms | "
        "time-to-verdict p50 ms | time-to-verdict p95 ms | schema valid | "
        "final schema valid | error rate | 429 rate | note |",
        "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | "
        "---: | --- |",
    ]

    def _num(value: Any, digits: int = 1) -> str:
        if value is None:
            return "n/a"
        if isinstance(value, float):
            return f"{value:.{digits}f}"
        return str(value)

    def _lat(value: Any, n: int) -> str:
        return f"{_num(value)} (n={n})"

    for row in report["providers"]:
        n = int(row.get("n_responses", 0))
        lines.append(
            f"| {row['name']} | {row['model'] or 'n/a'} | {row['status']} | "
            f"{row.get('routable', False)} | {n} | {_lat(row['latency_ms_p50'], n)} | "
            f"{_lat(row['latency_ms_p95'], n)} | {_lat(row['time_to_verdict_ms_p50'], n)} | "
            f"{_lat(row['time_to_verdict_ms_p95'], n)} | {_num(row['schema_valid_rate'], 3)} | "
            f"{_num(row['final_schema_valid_rate'], 3)} | {_num(row['error_rate'], 3)} | "
            f"{_num(row['rate_limited_429_rate'], 3)} | {row.get('note') or ''} |"
        )
    warnings = report.get("warnings") or []
    if warnings:
        lines += ["", "## Warnings", ""]
        lines += [f"- {warning}" for warning in warnings]
    lines.append("")
    return "\n".join(lines)
