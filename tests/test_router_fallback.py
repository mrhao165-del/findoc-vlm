"""Unit tests for ModelRouter: mismatch fallback, not_applicable non-fallback, vLLM 5xx."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from PIL import Image

from src.contracts.accounting_verifier import AccountingCheckStatus
from src.contracts.api_cache import APIBudgetGuard, IdempotentAPICache
from src.contracts.constants import (
    SPAN_FALLBACK_GEMINI,
    SPAN_LLM_VLLM,
    SPAN_VERIFY_ACCOUNTING,
)
from src.contracts.financial import (
    CurrencyUnit,
    FinancialExtraction,
    FinancialLineItem,
    ReportedTotals,
    StatementType,
)
from src.gateway.config import GatewaySettings
from src.gateway.router import ModelRouter, UpstreamUnavailableError
from src.gateway.tracing import GatewayTracer, RecordedSpan
from src.vectorstore.qdrant_manager import RetrievalHit


def _make_extraction(
    *,
    ticker: str = "VNM",
    statement_type: StatementType = StatementType.BALANCE_SHEET,
    total_assets: float | None = 52_000.0,
    total_liabilities_and_equity: float | None = 52_000.0,
) -> FinancialExtraction:
    return FinancialExtraction(
        company_ticker=ticker,
        company_name="CTCP Sữa Việt Nam",
        fiscal_year=2024,
        fiscal_period="FY",
        primary_period_label="31/12/2024",
        statement_type=statement_type,
        currency_unit=CurrencyUnit.BILLION_VND,
        is_partial_table=(total_assets is None or total_liabilities_and_equity is None),
        line_items=[
            FinancialLineItem(
                code="270",
                label_vi="TỔNG CỘNG TÀI SẢN",
                period_label="31/12/2024",
                value=total_assets,
                is_total_row=True,
            )
        ],
        reported_totals=ReportedTotals(
            total_assets=total_assets,
            total_liabilities_and_equity=total_liabilities_and_equity,
        ),
    )


def _sample_hits(*, score: float = 0.88, image_uri: str | None = None) -> list[RetrievalHit]:
    payload: dict[str, Any] = {
        "doc_id": "VNM_2024_AR",
        "ticker": "VNM",
        "fiscal_year": 2024,
        "page_num": 6,
        "chunk_index": 0,
        "pipeline_type": "ocr",
        "has_table": True,
        "statement_type": "balance_sheet",
        "text_markdown": "| Chỉ tiêu | 31/12/2024 |\n|---|---|\n| TỔNG CỘNG TÀI SẢN | 52,000 |",
    }
    if image_uri is not None:
        payload["image_uri"] = image_uri
    return [RetrievalHit(point_id="p1", score=score, payload=payload)]


def _vllm_chat_response(content: str, *, p_tok: int = 320, c_tok: int = 180) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "id": "cmpl-test",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": content}}],
            "usage": {"prompt_tokens": p_tok, "completion_tokens": c_tok},
        },
    )


@pytest.mark.asyncio
async def test_verified_balance_sheet_uses_vllm_no_fallback_and_emits_spans(tmp_path: Path) -> None:
    captured_payloads: list[dict[str, Any]] = []
    valid_json = _make_extraction(
        total_assets=52_000.0, total_liabilities_and_equity=52_000.0
    ).model_dump_json()

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200, text="ok")
        captured_payloads.append(json.loads(request.content.decode("utf-8")))
        return _vllm_chat_response(valid_json)

    gemini_calls = 0

    async def fake_gemini(*_args: Any) -> tuple[str, int, int, float]:
        nonlocal gemini_calls
        gemini_calls += 1
        return valid_json, 100, 50, 120.0

    sink: list[RecordedSpan] = []
    tracer = GatewayTracer(record_sink=sink)
    settings = GatewaySettings(
        vllm_base_url="http://mock-vllm.local:8000/v1",
        vllm_max_tokens=2048,
        vllm_timeout_seconds=90.0,
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        router = ModelRouter(
            settings=settings,
            http_client=client,
            api_cache=IdempotentAPICache(tmp_path / "cache.sqlite"),
            gemini_caller=fake_gemini,
        )
        with tracer.start_query_trace(request_id="req-1", query="Tổng tài sản VNM 2024?") as trace:
            res = await router.route_and_generate(
                query="Tổng tài sản VNM 2024?",
                hits=_sample_hits(),
                pipeline="ocr",
                extract_structured=True,
                trace=trace,
            )

    assert res.fallback_triggered is False
    assert res.fallback_reason is None
    assert gemini_calls == 0
    assert res.accounting_check is not None
    assert res.accounting_check.status == AccountingCheckStatus.VERIFIED
    assert res.tunnel_rtt_ms is not None
    assert res.vllm_inference_ms is not None
    assert captured_payloads[0]["max_tokens"] == 2048
    assert captured_payloads[0]["response_format"]["json_schema"]["strict"] is True
    span_names = [s.name for s in sink]
    assert SPAN_LLM_VLLM in span_names
    assert SPAN_VERIFY_ACCOUNTING in span_names
    assert SPAN_FALLBACK_GEMINI not in span_names


@pytest.mark.asyncio
async def test_not_applicable_partial_table_never_triggers_fallback(tmp_path: Path) -> None:
    partial_json = _make_extraction(
        statement_type=StatementType.BALANCE_SHEET,
        total_assets=52_000.0,
        total_liabilities_and_equity=None,
    ).model_dump_json()

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200, text="ok")
        return _vllm_chat_response(partial_json)

    gemini_calls = 0

    async def fake_gemini(*_args: Any) -> tuple[str, int, int, float]:
        nonlocal gemini_calls
        gemini_calls += 1
        return partial_json, 100, 50, 80.0

    tracer = GatewayTracer()
    settings = GatewaySettings(vllm_base_url="http://mock-vllm.local:8000/v1")
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        router = ModelRouter(
            settings=settings,
            http_client=client,
            api_cache=IdempotentAPICache(tmp_path / "cache.sqlite"),
            gemini_caller=fake_gemini,
        )
        with tracer.start_query_trace(request_id="req-na", query="Tài sản VNM trang 1") as trace:
            res = await router.route_and_generate(
                query="Tài sản VNM trang 1",
                hits=_sample_hits(),
                pipeline="ocr",
                extract_structured=True,
                trace=trace,
            )

    assert res.accounting_check is not None
    assert res.accounting_check.status == AccountingCheckStatus.NOT_APPLICABLE
    assert res.fallback_triggered is False
    assert gemini_calls == 0


@pytest.mark.asyncio
async def test_accounting_mismatch_triggers_gemini_fallback_with_cache(tmp_path: Path) -> None:
    bad_json = _make_extraction(
        total_assets=52_000.0, total_liabilities_and_equity=41_000.0
    ).model_dump_json()
    fixed_json = _make_extraction(
        total_assets=52_000.0, total_liabilities_and_equity=52_000.0
    ).model_dump_json()

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200, text="ok")
        return _vllm_chat_response(bad_json)

    gemini_calls = 0

    async def fake_gemini(*_args: Any) -> tuple[str, int, int, float]:
        nonlocal gemini_calls
        gemini_calls += 1
        return fixed_json, 800, 250, 310.0

    sink: list[RecordedSpan] = []
    tracer = GatewayTracer(record_sink=sink)
    settings = GatewaySettings(
        vllm_base_url="http://mock-vllm.local:8000/v1",
        gemini_fallback_model="gemini-3.5-flash-lite",
    )
    api_cache = IdempotentAPICache(tmp_path / "cache.sqlite")
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        router = ModelRouter(
            settings=settings,
            http_client=client,
            api_cache=api_cache,
            gemini_caller=fake_gemini,
        )
        with tracer.start_query_trace(request_id="req-mm-1", query="Tổng tài sản VNM?") as trace:
            res1 = await router.route_and_generate(
                query="Tổng tài sản VNM?",
                hits=_sample_hits(),
                pipeline="ocr",
                extract_structured=True,
                trace=trace,
            )
        # Second identical fallback hits IdempotentAPICache at $0 marginal Gemini calls
        with tracer.start_query_trace(request_id="req-mm-2", query="Tổng tài sản VNM?") as trace2:
            res2 = await router.route_and_generate(
                query="Tổng tài sản VNM?",
                hits=_sample_hits(),
                pipeline="ocr",
                extract_structured=True,
                trace=trace2,
            )

    assert res1.fallback_triggered is True
    assert res1.fallback_reason == "accounting_mismatch"
    assert res1.model_used == "gemini-3.5-flash-lite"
    assert res1.accounting_check is not None
    assert res1.accounting_check.status == AccountingCheckStatus.VERIFIED
    assert res2.fallback_triggered is True
    assert gemini_calls == 1
    assert api_cache.hits == 1
    assert any(s.name == SPAN_FALLBACK_GEMINI for s in sink)


@pytest.mark.asyncio
async def test_schema_validation_retries_once_then_falls_back(tmp_path: Path) -> None:
    vllm_calls = 0
    fixed_json = _make_extraction().model_dump_json()

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal vllm_calls
        if request.url.path == "/health":
            return httpx.Response(200, text="ok")
        vllm_calls += 1
        return _vllm_chat_response('{"invalid_field": 123}')

    async def fake_gemini(*_args: Any) -> tuple[str, int, int, float]:
        return fixed_json, 400, 150, 200.0

    tracer = GatewayTracer()
    settings = GatewaySettings(vllm_base_url="http://mock-vllm.local:8000/v1")
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        router = ModelRouter(
            settings=settings,
            http_client=client,
            api_cache=IdempotentAPICache(tmp_path / "cache.sqlite"),
            gemini_caller=fake_gemini,
        )
        with tracer.start_query_trace(request_id="req-schema", query="VNM?") as trace:
            res = await router.route_and_generate(
                query="VNM?",
                hits=_sample_hits(),
                pipeline="ocr",
                extract_structured=True,
                trace=trace,
            )

    assert vllm_calls == 2  # Primary + 1 repair retry before fallback
    assert res.fallback_triggered is True
    assert res.fallback_reason == "schema_validation_failed"


@pytest.mark.asyncio
async def test_vllm_5xx_triggers_gemini_fallback_and_budget_guard_blocks_overspend(
    tmp_path: Path,
) -> None:
    fixed_json = _make_extraction().model_dump_json()

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200, text="ok")
        return httpx.Response(503, text="vLLM overloaded")

    gemini_calls = 0

    async def fake_gemini(*_args: Any) -> tuple[str, int, int, float]:
        nonlocal gemini_calls
        gemini_calls += 1
        return fixed_json, 500, 200, 210.0

    tracer = GatewayTracer()
    settings = GatewaySettings(vllm_base_url="http://mock-vllm.local:8000/v1")
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        router_ok = ModelRouter(
            settings=settings,
            http_client=client,
            api_cache=IdempotentAPICache(tmp_path / "cache_ok.sqlite"),
            gemini_caller=fake_gemini,
        )
        with tracer.start_query_trace(request_id="req-503", query="VNM 2024?") as trace:
            res = await router_ok.route_and_generate(
                query="VNM 2024?",
                hits=_sample_hits(),
                pipeline="ocr",
                extract_structured=True,
                trace=trace,
            )
        assert res.fallback_triggered is True
        assert res.fallback_reason == "vllm_error"
        assert gemini_calls == 1

        # Zero-budget router MUST block Gemini call BEFORE network invocation
        router_capped = ModelRouter(
            settings=settings,
            http_client=client,
            api_cache=IdempotentAPICache(tmp_path / "cache_cap.sqlite"),
            budget_guard=APIBudgetGuard(max_budget_usd=0.0),
            gemini_caller=fake_gemini,
        )
        with (
            tracer.start_query_trace(request_id="req-cap", query="VNM cap?") as trace2,
            pytest.raises(UpstreamUnavailableError, match="budget cap"),
        ):
            await router_capped.route_and_generate(
                query="VNM cap?",
                hits=_sample_hits(),
                pipeline="ocr",
                extract_structured=True,
                trace=trace2,
            )
        assert gemini_calls == 1


@pytest.mark.asyncio
async def test_low_ocr_retrieval_score_with_local_image_triggers_visual_fallback(
    tmp_path: Path,
) -> None:
    img_path = tmp_path / "page_scan.png"
    Image.new("RGB", (600, 800), color=(245, 245, 245)).save(img_path)

    vllm_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal vllm_calls
        vllm_calls += 1
        return httpx.Response(200, text="ok")

    seen_image_bytes: list[bytes | None] = []
    fixed_json = _make_extraction().model_dump_json()

    async def fake_gemini(
        _model: str,
        _prompt: str,
        img_bytes: bytes | None,
        _structured: bool,
        _max_tok: int,
    ) -> tuple[str, int, int, float]:
        seen_image_bytes.append(img_bytes)
        return fixed_json, 1200, 220, 410.0

    tracer = GatewayTracer()
    settings = GatewaySettings(
        vllm_base_url="http://mock-vllm.local:8000/v1",
        retrieval_min_score=0.35,
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        router = ModelRouter(
            settings=settings,
            http_client=client,
            api_cache=IdempotentAPICache(tmp_path / "cache_vis.sqlite"),
            gemini_caller=fake_gemini,
            repo_root=tmp_path,
        )
        with tracer.start_query_trace(request_id="req-low", query="Trang scan VNM") as trace:
            res = await router.route_and_generate(
                query="Trang scan VNM",
                hits=_sample_hits(score=0.22, image_uri=img_path.name),
                pipeline="ocr",
                extract_structured=True,
                trace=trace,
            )

    assert vllm_calls == 0
    assert res.fallback_triggered is True
    assert res.fallback_reason == "low_retrieval_score_visual_inspect"
    assert seen_image_bytes and seen_image_bytes[0] is not None


@pytest.mark.asyncio
async def test_vllm_404_config_error_fails_loudly_without_burning_gemini_budget(
    tmp_path: Path,
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200, text="ok")
        return httpx.Response(404, text='{"error": "The model wrong-id does not exist."}')

    gemini_calls = 0

    async def fake_gemini(*_args: Any) -> tuple[str, int, int, float]:
        nonlocal gemini_calls
        gemini_calls += 1
        return _make_extraction().model_dump_json(), 100, 50, 100.0

    tracer = GatewayTracer()
    settings = GatewaySettings(
        vllm_base_url="http://mock-vllm.local:8000/v1",
        vllm_model_name="wrong-id",
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        router = ModelRouter(
            settings=settings,
            http_client=client,
            api_cache=IdempotentAPICache(tmp_path / "cache_404.sqlite"),
            gemini_caller=fake_gemini,
        )
        with (
            tracer.start_query_trace(request_id="req-404", query="VNM?") as trace,
            pytest.raises(UpstreamUnavailableError, match="HTTP 404"),
        ):
            await router.route_and_generate(
                query="VNM?",
                hits=_sample_hits(),
                pipeline="ocr",
                extract_structured=True,
                trace=trace,
            )

    assert gemini_calls == 0

