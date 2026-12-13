"""Pydantic v2 Financial Extraction Schema and OpenAI/vLLM strict JSON Schema transformer."""

from __future__ import annotations

import copy
import hashlib
import json
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class StatementType(StrEnum):
    BALANCE_SHEET = "balance_sheet"
    INCOME_STATEMENT = "income_statement"
    CASH_FLOW = "cash_flow"
    INVOICE = "invoice"
    FINANCIAL_NOTE = "financial_note"
    OTHER = "other"


class CurrencyUnit(StrEnum):
    VND = "VND"
    THOUSAND_VND = "thousand_VND"
    MILLION_VND = "million_VND"
    BILLION_VND = "billion_VND"
    USD = "USD"
    UNKNOWN = "unknown"


class FinancialLineItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    code: str | None = Field(
        default=None, description="VAS accounting code, e.g. '100', '270', '01'"
    )
    label_vi: str = Field(..., description="Original Vietnamese line item label")
    label_norm: str | None = Field(default=None, description="Normalized canonical key if mappable")
    period_label: str = Field(
        ..., description="Reporting period column header, e.g. '2024', '31/12/2024', 'Q4/2024'"
    )
    value: float | None = Field(
        default=None, description="Numeric value normalized to raw figure in currency_unit"
    )
    is_total_row: bool = Field(
        default=False, description="True if row represents a subtotal or grand total"
    )


class ReportedTotals(BaseModel):
    """Strongly-typed totals extracted STRICTLY from `primary_period_label`.

    Uses explicit nullable fields instead of free-form `dict[str, float]` so the JSON Schema
    satisfies both OpenAI/vLLM `strict: True` (`additionalProperties: false`) and Google Gemini
    `response_schema`, while eliminating VLM key-typo bugs.
    """

    model_config = ConfigDict(extra="forbid")

    total_assets: float | None = None
    total_liabilities_and_equity: float | None = None
    total_current_assets: float | None = None
    total_non_current_assets: float | None = None
    total_liabilities: float | None = None
    total_equity: float | None = None
    net_revenue: float | None = None
    cogs: float | None = None
    gross_profit: float | None = None
    beginning_cash: float | None = None
    net_cash_change: float | None = None
    ending_cash: float | None = None
    invoice_subtotal: float | None = None
    invoice_tax: float | None = None
    invoice_total: float | None = None


class FinancialExtraction(BaseModel):
    """Single-Source-of-Truth JSON Schema shared across SFT/DPO, vLLM, Gemini, and Eval Harness."""

    model_config = ConfigDict(extra="forbid")

    company_ticker: str | None = Field(
        default=None, description="3-letter VN stock ticker if present, e.g. 'VNM'"
    )
    company_name: str | None = Field(default=None)
    fiscal_year: int | None = Field(default=None, ge=1990, le=2035)
    fiscal_period: str | None = Field(
        default=None, description="e.g. 'FY', 'Q1', 'Q2', 'Q3', 'Q4', '6M'"
    )
    primary_period_label: str | None = Field(
        default=None,
        description="Most recent reporting period column header on the page (e.g. '31/12/2024')",
    )
    statement_type: StatementType
    currency_unit: CurrencyUnit
    is_partial_table: bool = Field(
        default=False,
        description="True if page is a continuation or partial section of a multi-page table",
    )
    line_items: list[FinancialLineItem] = Field(default_factory=list)
    reported_totals: ReportedTotals = Field(
        default_factory=ReportedTotals,
        description="Grand totals extracted strictly from `primary_period_label` when present",
    )


def _enforce_strict_node(node: Any) -> Any:
    """Recursively transform a JSON Schema node to satisfy OpenAI/vLLM `strict: True` rules."""
    if isinstance(node, list):
        return [_enforce_strict_node(item) for item in node]
    if not isinstance(node, dict):
        return node

    out: dict[str, Any] = {}
    # OpenAI/vLLM strict mode forbids sibling keywords alongside `$ref`
    if "$ref" in node:
        return {"$ref": node["$ref"]}

    for key, value in node.items():
        if key == "default":
            # Strip `default` so every property is explicitly supplied under `strict: True`
            continue
        out[key] = _enforce_strict_node(value)

    if out.get("type") == "object" or "properties" in out:
        out["additionalProperties"] = False
        props = out.get("properties")
        if isinstance(props, dict):
            out["required"] = list(props.keys())

    return out


def to_strict_json_schema(model_cls: type[BaseModel] = FinancialExtraction) -> dict[str, Any]:
    """Generate a strict JSON Schema compatible with OpenAI/vLLM `strict: True` and Gemini API."""
    raw_schema = copy.deepcopy(model_cls.model_json_schema())
    transformed = _enforce_strict_node(raw_schema)
    if not isinstance(transformed, dict):
        raise TypeError("Expected dict JSON Schema at root")
    return transformed


def vllm_response_format(model_cls: type[BaseModel] = FinancialExtraction) -> dict[str, Any]:
    """Build the OpenAI-standard `response_format` payload for vLLM guided JSON decoding."""
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "financial_extraction",
            "schema": to_strict_json_schema(model_cls),
            "strict": True,
        },
    }


def schema_sha256(model_cls: type[BaseModel] = FinancialExtraction) -> str:
    """Deterministic SHA-256 fingerprint of the strict JSON Schema for API cache invalidation."""
    canonical = json.dumps(to_strict_json_schema(model_cls), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
