"""Evaluation harness: item-level metrics, bootstrap CIs and split helpers."""

from sentinel.eval.harness import (
    DEFAULT_BUDGETS,
    REPORT_SCHEMA_VERSION,
    EvalError,
    evaluate_manifest,
    report_to_markdown,
    write_report,
)
from sentinel.eval.manifest import (
    DatasetIntegrityError,
    DatasetManifest,
    FrameRecord,
    GroundTruthItem,
    load_manifest,
    sha256_file,
    verify_manifest_files,
)
from sentinel.eval.metrics import (
    DEFAULT_BUDGET_PER,
    DEFAULT_N_BOOT,
    HAZARD_ITEM_TYPES,
    IOU_THRESHOLD,
    ItemScore,
    MetricResult,
    minimum_resolvable_budget,
    recall_at_budget,
    recall_at_threshold,
    score_frame_items,
)
from sentinel.eval.splits import (
    dedupe_hashes,
    dhash,
    dhash_file,
    hamming,
    split_by_session,
)

__all__ = [
    "DEFAULT_BUDGETS",
    "DEFAULT_BUDGET_PER",
    "DEFAULT_N_BOOT",
    "HAZARD_ITEM_TYPES",
    "IOU_THRESHOLD",
    "REPORT_SCHEMA_VERSION",
    "DatasetIntegrityError",
    "DatasetManifest",
    "EvalError",
    "FrameRecord",
    "GroundTruthItem",
    "ItemScore",
    "MetricResult",
    "dedupe_hashes",
    "dhash",
    "dhash_file",
    "evaluate_manifest",
    "hamming",
    "load_manifest",
    "minimum_resolvable_budget",
    "recall_at_budget",
    "recall_at_threshold",
    "report_to_markdown",
    "score_frame_items",
    "sha256_file",
    "split_by_session",
    "verify_manifest_files",
    "write_report",
]
