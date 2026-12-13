"""Extraction evaluation metrics: Unconstrained JSON Validity, Field F1, TEDS, Accounting."""

from __future__ import annotations

import json
import re
from typing import Any

from pydantic import BaseModel, ConfigDict, ValidationError

from src.contracts.accounting_verifier import AccountingCheckStatus, verify_accounting
from src.contracts.financial import (
    CurrencyUnit,
    FinancialExtraction,
    FinancialLineItem,
    StatementType,
)
from src.eval.teds import compute_teds, extraction_to_html_table
from src.eval.vn_number_normalizer import canonicalize_to_vnd, normalize_vi_text

_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$", re.IGNORECASE)
_PERIOD_PREFIX_RE = re.compile(r"^(?:tại\s+ngày|năm|ngày|quý|kỳ|year|fy)\s+", re.IGNORECASE)
_PERIOD_UNIT_SUFFIX_RE = re.compile(
    r"\s*(?:\(?\s*(?:triệu|tỷ|nghìn|ngàn)?\s*(?:vn[dđ]|đồng|usd)\s*\)?)\s*$",
    re.IGNORECASE,
)
_REL_TOLERANCE = 1e-4
_ABS_TOLERANCE = 1e-6


class SampleEvalResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    record_id: str
    raw_json_valid: bool
    fenced_json_valid: bool
    tp: int = 0
    fp: int = 0
    fn: int = 0
    field_f1: float = 0.0
    teds_struct: float = 0.0
    teds_full: float = 0.0
    gt_accounting_status: AccountingCheckStatus
    pred_accounting_status: AccountingCheckStatus | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    latency_ms: float = 0.0


class AggregateEvalMetrics(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sample_size: int
    eval_mode: str  # "unconstrained" | "constrained"
    unconstrained_json_validity_rate: float | None = None
    diagnostic_fenced_json_validity_rate: float | None = None
    precision: float
    recall: float
    field_f1: float
    mean_teds_struct: float
    mean_teds_full: float
    accounting_applicable_count: int
    accounting_verified_count: int
    accounting_verified_rate: float | None = None
    total_prompt_tokens: int
    total_completion_tokens: int
    total_cost_usd: float
    cost_per_1k_pages_usd: float
    mean_latency_ms: float


def parse_extraction_raw(raw_text: str) -> tuple[FinancialExtraction | None, bool, bool]:
    """Parse raw model string strictly (`raw_json_valid`) and stripped (`fenced_json_valid`)."""
    raw_ok = False
    fenced_ok = False
    parsed_model: FinancialExtraction | None = None

    stripped = raw_text.strip()
    try:
        obj = json.loads(stripped)
        parsed_model = FinancialExtraction.model_validate(obj)
        raw_ok = True
        fenced_ok = True
        return parsed_model, raw_ok, fenced_ok
    except (json.JSONDecodeError, ValidationError, TypeError):
        pass

    unfenced = _FENCE_RE.sub("", stripped).strip()
    if unfenced != stripped:
        try:
            obj2 = json.loads(unfenced)
            parsed_model = FinancialExtraction.model_validate(obj2)
            fenced_ok = True
        except (json.JSONDecodeError, ValidationError, TypeError):
            parsed_model = None

    return parsed_model, raw_ok, fenced_ok


def _normalize_period(
    period: str,
    *,
    statement_type: StatementType | None = None,
) -> str:
    norm = normalize_vi_text(period)
    if statement_type == StatementType.INVOICE and norm in ("", "receipt", "invoice"):
        return "invoice_receipt"
    norm = _PERIOD_UNIT_SUFFIX_RE.sub("", norm).strip()
    return _PERIOD_PREFIX_RE.sub("", norm).strip()


def _numeric_equal(a: float | None, b: float | None) -> bool:
    if a is None and b is None:
        return True
    if a is None or b is None:
        return False
    diff = abs(a - b)
    if diff <= _ABS_TOLERANCE:
        return True
    denom = max(abs(a), abs(b), 1.0)
    return (diff / denom) <= _REL_TOLERANCE


def _line_item_matches(
    pred: FinancialLineItem,
    pred_unit: CurrencyUnit,
    gt: FinancialLineItem,
    gt_unit: CurrencyUnit,
    *,
    statement_type: StatementType,
) -> bool:
    if _normalize_period(pred.period_label, statement_type=statement_type) != _normalize_period(
        gt.period_label, statement_type=statement_type
    ):
        return False

    pred_code = (pred.code or "").strip()
    gt_code = (gt.code or "").strip()
    if pred_code and gt_code:
        key_match = pred_code == gt_code
    else:
        # Always prioritize normalized original label_vi; fall back to label_norm only if empty
        pred_lbl = normalize_vi_text(pred.label_vi) or normalize_vi_text(pred.label_norm or "")
        gt_lbl = normalize_vi_text(gt.label_vi) or normalize_vi_text(gt.label_norm or "")
        key_match = bool(pred_lbl and pred_lbl == gt_lbl)
    if not key_match:
        return False

    p_val = canonicalize_to_vnd(pred.value, pred_unit)
    g_val = canonicalize_to_vnd(gt.value, gt_unit)
    return _numeric_equal(p_val, g_val)


def _metadata_and_totals_counts(
    pred: FinancialExtraction,
    gt: FinancialExtraction,
) -> tuple[int, int, int]:
    """Compute (tp, fp, fn) over top-level metadata fields and ReportedTotals."""
    tp = fp = fn = 0

    meta_fields = ("company_ticker", "fiscal_year", "statement_type", "currency_unit")
    for name in meta_fields:
        pv: Any = getattr(pred, name)
        gv: Any = getattr(gt, name)
        if name == "company_ticker":
            pv = pv.strip().upper() if isinstance(pv, str) and pv.strip() else None
            gv = gv.strip().upper() if isinstance(gv, str) and gv.strip() else None
        if gv is None and pv is None:
            continue
        if gv is not None and pv == gv:
            tp += 1
        elif gv is not None and pv is None:
            fn += 1
        elif gv is None and pv is not None:
            fp += 1
        else:
            fp += 1
            fn += 1

    # Compare non-None ReportedTotals canonicalized to VND
    for field_name in type(gt.reported_totals).model_fields:
        pv_raw: float | None = getattr(pred.reported_totals, field_name)
        gv_raw: float | None = getattr(gt.reported_totals, field_name)
        pv_num = canonicalize_to_vnd(pv_raw, pred.currency_unit)
        gv_num = canonicalize_to_vnd(gv_raw, gt.currency_unit)
        if gv_num is None and pv_num is None:
            continue
        if gv_num is not None and pv_num is not None and _numeric_equal(pv_num, gv_num):
            tp += 1
        elif gv_num is not None and pv_num is None:
            fn += 1
        elif gv_num is None and pv_num is not None:
            fp += 1
        else:
            fp += 1
            fn += 1

    return tp, fp, fn


def compute_field_counts(
    pred: FinancialExtraction | None,
    gt: FinancialExtraction,
) -> tuple[int, int, int]:
    """Compute micro (tp, fp, fn) across metadata, ReportedTotals, and greedy 1-to-1 line_items."""
    if pred is None:
        _, _, meta_fn = _metadata_and_totals_counts(
            FinancialExtraction(
                statement_type=gt.statement_type,
                currency_unit=gt.currency_unit,
            ),
            gt,
        )
        # Every metadata/totals/line_item in GT is missed
        gt_non_null_meta = sum(
            1
            for name in ("company_ticker", "fiscal_year", "statement_type", "currency_unit")
            if getattr(gt, name) is not None
        )
        gt_non_null_totals = sum(
            1
            for f in type(gt.reported_totals).model_fields
            if getattr(gt.reported_totals, f) is not None
        )
        _ = meta_fn
        return 0, 0, gt_non_null_meta + gt_non_null_totals + len(gt.line_items)

    tp, fp, fn = _metadata_and_totals_counts(pred, gt)

    matched_gt: set[int] = set()
    for p_item in pred.line_items:
        found_idx: int | None = None
        for idx, g_item in enumerate(gt.line_items):
            if idx in matched_gt:
                continue
            if _line_item_matches(
                p_item,
                pred.currency_unit,
                g_item,
                gt.currency_unit,
                statement_type=gt.statement_type,
            ):
                found_idx = idx
                break
        if found_idx is not None:
            matched_gt.add(found_idx)
            tp += 1
        else:
            fp += 1

    fn += len(gt.line_items) - len(matched_gt)
    return tp, fp, fn


def _f1_from_counts(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return prec, rec, f1


def evaluate_sample(
    *,
    record_id: str,
    raw_output: str,
    gt_extraction: FinancialExtraction,
    gt_html: str | None = None,
    use_raw_gt_html: bool = False,
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    cost_usd: float = 0.0,
    latency_ms: float = 0.0,
) -> SampleEvalResult:
    """Evaluate a single raw model output against ground truth without mutating inputs."""
    pred_model, raw_ok, fenced_ok = parse_extraction_raw(raw_output)
    gt_acc = verify_accounting(gt_extraction)
    pred_acc = verify_accounting(pred_model) if pred_model is not None else None

    tp, fp, fn = compute_field_counts(pred_model, gt_extraction)
    _, _, f1 = _f1_from_counts(tp, fp, fn)

    effective_gt_html = (
        gt_html
        if (use_raw_gt_html and gt_html)
        else extraction_to_html_table(gt_extraction)
    )
    if pred_model is not None:
        pred_html = extraction_to_html_table(pred_model)
        teds_res = compute_teds(pred_html, effective_gt_html)
    else:
        teds_res = compute_teds("", effective_gt_html)

    return SampleEvalResult(
        record_id=record_id,
        raw_json_valid=raw_ok,
        fenced_json_valid=fenced_ok,
        tp=tp,
        fp=fp,
        fn=fn,
        field_f1=round(f1, 6),
        teds_struct=teds_res.teds_struct,
        teds_full=teds_res.teds_full,
        gt_accounting_status=gt_acc.status,
        pred_accounting_status=pred_acc.status if pred_acc is not None else None,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        cost_usd=cost_usd,
        latency_ms=latency_ms,
    )


def aggregate_metrics(
    samples: list[SampleEvalResult],
    *,
    eval_mode: str,
    gpu_seconds_total: float = 0.0,
    gpu_hourly_rate_usd: float = 0.80,
) -> AggregateEvalMetrics:
    """Aggregate sample scores into Table-1 metrics.

    Note: `accounting_verified_rate` counts ONLY samples where ground-truth
    `gt_accounting_status == VERIFIED` (excluding `NOT_APPLICABLE` partial pages).
    """
    n = len(samples)
    if n == 0:
        return AggregateEvalMetrics(
            sample_size=0,
            eval_mode=eval_mode,
            unconstrained_json_validity_rate=0.0 if eval_mode == "unconstrained" else None,
            diagnostic_fenced_json_validity_rate=0.0 if eval_mode == "unconstrained" else None,
            precision=0.0,
            recall=0.0,
            field_f1=0.0,
            mean_teds_struct=0.0,
            mean_teds_full=0.0,
            accounting_applicable_count=0,
            accounting_verified_count=0,
            accounting_verified_rate=None,
            total_prompt_tokens=0,
            total_completion_tokens=0,
            total_cost_usd=0.0,
            cost_per_1k_pages_usd=0.0,
            mean_latency_ms=0.0,
        )

    tp = sum(s.tp for s in samples)
    fp = sum(s.fp for s in samples)
    fn = sum(s.fn for s in samples)
    prec, rec, f1 = _f1_from_counts(tp, fp, fn)

    applicable = [s for s in samples if s.gt_accounting_status == AccountingCheckStatus.VERIFIED]
    verified_hits = sum(
        1 for s in applicable if s.pred_accounting_status == AccountingCheckStatus.VERIFIED
    )
    acc_rate = round(verified_hits / len(applicable), 6) if applicable else None

    api_cost = sum(s.cost_usd for s in samples)
    gpu_cost = (gpu_seconds_total / 3600.0) * gpu_hourly_rate_usd if gpu_seconds_total > 0 else 0.0
    total_cost = api_cost + gpu_cost
    cost_1k = (total_cost / float(n)) * 1000.0

    raw_valid_rate = (
        round(sum(1 for s in samples if s.raw_json_valid) / float(n), 6)
        if eval_mode == "unconstrained"
        else None
    )
    fenced_valid_rate = (
        round(sum(1 for s in samples if s.fenced_json_valid) / float(n), 6)
        if eval_mode == "unconstrained"
        else None
    )

    return AggregateEvalMetrics(
        sample_size=n,
        eval_mode=eval_mode,
        unconstrained_json_validity_rate=raw_valid_rate,
        diagnostic_fenced_json_validity_rate=fenced_valid_rate,
        precision=round(prec, 6),
        recall=round(rec, 6),
        field_f1=round(f1, 6),
        mean_teds_struct=round(sum(s.teds_struct for s in samples) / float(n), 6),
        mean_teds_full=round(sum(s.teds_full for s in samples) / float(n), 6),
        accounting_applicable_count=len(applicable),
        accounting_verified_count=verified_hits,
        accounting_verified_rate=acc_rate,
        total_prompt_tokens=sum(s.prompt_tokens for s in samples),
        total_completion_tokens=sum(s.completion_tokens for s in samples),
        total_cost_usd=round(total_cost, 6),
        cost_per_1k_pages_usd=round(cost_1k, 4),
        mean_latency_ms=round(sum(s.latency_ms for s in samples) / float(n), 2),
    )
