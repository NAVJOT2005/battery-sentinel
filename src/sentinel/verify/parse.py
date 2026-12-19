"""Parse verifier replies and apply guardrails."""

from __future__ import annotations

import json
from typing import Any

from pydantic import ValidationError

from sentinel.schemas import ItemType, Verdict, VerifierOutput


class SchemaError(ValueError):
    """The provider reply is not valid JSON or fails the output schema."""


def parse_verifier_output(text: str) -> VerifierOutput:
    """Parse one provider reply. Reject code fences, extra keys and missing fields."""
    if not isinstance(text, str) or not text.strip():
        raise SchemaError("empty reply")
    raw = text.strip()
    if raw.startswith("```"):
        first_newline = raw.find("\n")
        if first_newline == -1:
            raise SchemaError("reply is only a code fence")
        raw = raw[first_newline + 1 :].strip()
        if raw.endswith("```"):
            raw = raw[:-3].strip()
    start = raw.find("{")
    end = raw.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise SchemaError("reply has no JSON object")
    try:
        data: Any = json.loads(raw[start : end + 1])
    except json.JSONDecodeError as exc:
        raise SchemaError(f"invalid JSON: {exc.msg}") from exc
    if not isinstance(data, dict):
        raise SchemaError("reply JSON is not an object")
    try:
        return VerifierOutput.model_validate(data)
    except ValidationError as exc:
        errors = ", ".join(error["loc"][0] if error["loc"] else "?" for error in exc.errors())
        raise SchemaError(f"schema validation failed: {errors}") from exc


def apply_guardrails(
    output: VerifierOutput, detector_score: float, trigger_high: float
) -> tuple[VerifierOutput, str | None]:
    """Apply the guardrails. Return the output and the guardrail name (or None).

    - battery_visible needs visible evidence. Empty evidence downgrades to inspect.
    - A high detector score contradicted by a ``clear`` verdict downgrades to inspect.
    """
    note: str | None = None
    verdict = output.verdict
    reason = output.reason
    if verdict is Verdict.BATTERY_VISIBLE and not output.evidence_visible.strip():
        verdict = Verdict.INSPECT
        reason = "empty_evidence"
        note = "battery_visible_empty_evidence"
    if verdict is Verdict.CLEAR and detector_score >= trigger_high:
        verdict = Verdict.INSPECT
        reason = "contradicts_high_detector"
        note = "clear_contradicts_high_detector"
    if verdict is output.verdict and reason == output.reason:
        return output, note
    updated = VerifierOutput(
        verdict=verdict,
        item_type=output.item_type if output.item_type else ItemType.UNKNOWN,
        evidence_visible=output.evidence_visible,
        confidence=output.confidence,
        reason=reason,
    )
    return updated, note
