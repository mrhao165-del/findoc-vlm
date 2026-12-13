"""Independent Evaluation Harness for FinDoc-VLM (VN numbers, TEDS, Field F1, Accounting)."""

from src.eval.metrics import (
    AggregateEvalMetrics,
    SampleEvalResult,
    aggregate_metrics,
    evaluate_sample,
)
from src.eval.teds import TEDSResult, compute_teds, extraction_to_html_table
from src.eval.vn_number_normalizer import (
    canonicalize_to_vnd,
    infer_document_decimal_hint,
    normalize_vi_text,
    normalize_vn_number,
)

__all__ = [
    "AggregateEvalMetrics",
    "SampleEvalResult",
    "TEDSResult",
    "aggregate_metrics",
    "canonicalize_to_vnd",
    "compute_teds",
    "evaluate_sample",
    "extraction_to_html_table",
    "infer_document_decimal_hint",
    "normalize_vi_text",
    "normalize_vn_number",
]
