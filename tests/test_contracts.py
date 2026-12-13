"""Contract tests for constants, Pydantic schemas, strict JSON Schema, API, and provenance."""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError

from src.contracts import (
    BGE_M3_EMBEDDING_DIM,
    COLPALI_EMBEDDING_DIM,
    GATEWAY_DEFAULT_PORT,
    IMAGE_DPI,
    VLLM_DEFAULT_PORT,
    VLM_MAX_PIXELS,
    VLM_MIN_PIXELS,
    CurrencyUnit,
    FinancialExtraction,
    FinancialLineItem,
    IngestRequest,
    QueryRequest,
    ReportedTotals,
    StatementType,
    build_provenance,
    schema_sha256,
    to_strict_json_schema,
    vllm_response_format,
)


def _walk_schema_nodes(node: Any) -> list[dict[str, Any]]:
    collected: list[dict[str, Any]] = []
    if isinstance(node, dict):
        collected.append(node)
        for val in node.values():
            collected.extend(_walk_schema_nodes(val))
    elif isinstance(node, list):
        for item in node:
            collected.extend(_walk_schema_nodes(item))
    return collected


def test_locked_constants_parity() -> None:
    assert IMAGE_DPI == 150
    assert VLM_MIN_PIXELS == 256 * 28 * 28 == 200_704
    assert VLM_MAX_PIXELS == 1280 * 28 * 28 == 1_003_520
    assert GATEWAY_DEFAULT_PORT == 8080
    assert VLLM_DEFAULT_PORT == 8000
    assert GATEWAY_DEFAULT_PORT != VLLM_DEFAULT_PORT
    assert BGE_M3_EMBEDDING_DIM == 1024
    assert COLPALI_EMBEDDING_DIM == 128


def test_financial_extraction_forbids_extra_and_typo_keys() -> None:
    # Valid payload with strongly-typed ReportedTotals anchored to primary_period_label
    extraction = FinancialExtraction(
        company_ticker="VNM",
        fiscal_year=2024,
        primary_period_label="31/12/2024",
        statement_type=StatementType.BALANCE_SHEET,
        currency_unit=CurrencyUnit.MILLION_VND,
        line_items=[
            FinancialLineItem(
                code="270",
                label_vi="TỔNG CỘNG TÀI SẢN",
                period_label="31/12/2024",
                value=55_000_000.0,
                is_total_row=True,
            )
        ],
        reported_totals=ReportedTotals(
            total_assets=55_000_000.0,
            total_liabilities_and_equity=55_000_000.0,
        ),
    )
    assert extraction.primary_period_label == "31/12/2024"

    # Typo key in ReportedTotals MUST raise ValidationError (extra="forbid")
    with pytest.raises(ValidationError):
        ReportedTotals.model_validate({"total_asset": 100.0})

    # Extra key on root FinancialExtraction MUST raise ValidationError
    with pytest.raises(ValidationError):
        FinancialExtraction.model_validate(
            {
                "statement_type": "balance_sheet",
                "currency_unit": "VND",
                "unexpected_field": True,
            }
        )


def test_strict_json_schema_compatible_with_vllm_and_gemini() -> None:
    strict_schema = to_strict_json_schema(FinancialExtraction)
    all_nodes = _walk_schema_nodes(strict_schema)

    object_nodes = [n for n in all_nodes if n.get("type") == "object" or "properties" in n]
    assert len(object_nodes) >= 3  # FinancialExtraction, FinancialLineItem, ReportedTotals

    for obj in object_nodes:
        # No free-form dicts (`additionalProperties: true` or dict-typed `additionalProperties`)
        assert obj.get("additionalProperties") is False
        props = obj.get("properties")
        assert isinstance(props, dict) and len(props) > 0
        # OpenAI/vLLM strict: True mandates EVERY property in `required`
        assert set(obj.get("required", [])) == set(props.keys())

    # OpenAI/vLLM strict: True forbids sibling keys alongside `$ref`
    for node in all_nodes:
        if "$ref" in node:
            assert set(node.keys()) == {"$ref"}

    rf = vllm_response_format(FinancialExtraction)
    assert rf["type"] == "json_schema"
    assert rf["json_schema"]["strict"] is True
    assert rf["json_schema"]["name"] == "financial_extraction"
    assert len(schema_sha256(FinancialExtraction)) == 64
    assert schema_sha256(FinancialExtraction) == schema_sha256(FinancialExtraction)


def test_api_request_contracts_and_provenance() -> None:
    ingest = IngestRequest(
        doc_id="VNM_2024_AR",
        ticker="VNM",
        fiscal_year=2024,
        file_uri="data/sample_fixtures/vnm_2024.pdf",
        pipeline="ocr",
    )
    assert ingest.pipeline == "ocr"

    query = QueryRequest(query="Doanh thu năm 2024 của Vinamilk?")
    assert query.use_cache is True
    assert query.top_k == 5

    prov = build_provenance(
        mode="smoke",
        gpu_type="CPU",
        sample_size=20,
        dvc_data_hash="abc123",
    )
    assert prov.git_commit != "unknown"
    assert prov.image_dpi == IMAGE_DPI
    assert prov.vlm_min_pixels == VLM_MIN_PIXELS
    assert prov.vlm_max_pixels == VLM_MAX_PIXELS
    assert prov.timestamp_utc.endswith("Z")
