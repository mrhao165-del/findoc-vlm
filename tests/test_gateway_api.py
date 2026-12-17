"""Contract tests for FastAPI Gateway endpoints, vision 503, DLQ transition, and Table 4B CLI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from benchmarks.summarize_loadtest import build_loadtest_report
from src.contracts.api import IngestRequest, JobStatus
from src.contracts.constants import (
    BGE_M3_EMBEDDING_DIM,
    SPAN_CACHE_LOOKUP,
    SPAN_LLM_VLLM,
    SPAN_QUERY_NORMALIZE,
    SPAN_RETRIEVAL_QDRANT,
    SPAN_VERIFY_ACCOUNTING,
)
from src.contracts.financial import (
    CurrencyUnit,
    FinancialExtraction,
    FinancialLineItem,
    ReportedTotals,
    StatementType,
)
from src.contracts.query_normalizer import QueryNormalizer
from src.gateway.config import GatewaySettings
from src.gateway.main import GatewayRuntime, ThreadSafeQueryEncoder, create_app
from src.gateway.router import ModelRouter
from src.gateway.semantic_cache import RedisSemanticCache
from src.gateway.tracing import GatewayTracer, RecordedSpan
from src.ingestion.worker import DLQ_LIST_KEY, JobStateStore, execute_ingest_with_retry_policy
from src.vectorstore.qdrant_manager import OcrChunkPayload, QdrantManager
from tests.test_semantic_cache_isolation import _FakeRediSearchRedis


class _FakeJobRedis:
    """In-memory Redis DB 1 double for `JobStateStore` and DLQ contract verification."""

    def __init__(self) -> None:
        self.hashes: dict[str, dict[str, str]] = {}
        self.lists: dict[str, list[str]] = {}

    def hset(self, key: str, mapping: dict[str, str]) -> int:
        bucket = self.hashes.setdefault(key, {})
        bucket.update({str(k): str(v) for k, v in mapping.items()})
        return len(mapping)

    def hgetall(self, key: str) -> dict[str, str]:
        return dict(self.hashes.get(key, {}))

    def rpush(self, key: str, value: str) -> int:
        lst = self.lists.setdefault(key, [])
        lst.append(value)
        return len(lst)

    def llen(self, key: str) -> int:
        return len(self.lists.get(key, []))

    def lrange(self, key: str, start: int, end: int) -> list[str]:
        lst = self.lists.get(key, [])
        if end == -1:
            return lst[start:]
        return lst[start : end + 1]

    def pipeline(self, transaction: bool = True) -> _FakeJobPipe:
        return _FakeJobPipe(self)


class _FakeJobPipe:
    def __init__(self, store: _FakeJobRedis) -> None:
        self._store = store
        self._ops: list[tuple[str, Any]] = []

    def hset(self, key: str, mapping: dict[str, str]) -> _FakeJobPipe:
        self._ops.append(("hset", (key, mapping)))
        return self

    def rpush(self, key: str, value: str) -> _FakeJobPipe:
        self._ops.append(("rpush", (key, value)))
        return self

    def execute(self) -> list[Any]:
        out: list[Any] = []
        for op, args in self._ops:
            if op == "hset":
                out.append(self._store.hset(*args))
            elif op == "rpush":
                out.append(self._store.rpush(*args))
        self._ops.clear()
        return out


class _DeterministicEncoder:
    """Test-only 1024-dim encoder returning identical vectors to stress pre-filter isolation."""

    def __init__(self) -> None:
        rng = np.random.default_rng(123)
        vec = rng.standard_normal(BGE_M3_EMBEDDING_DIM).astype(np.float32)
        self._vec = vec / np.linalg.norm(vec)

    def encode(self, texts: list[str], *, batch_size: int = 1) -> np.ndarray:
        return np.repeat(self._vec[None, :], len(texts), axis=0)


def _extraction_json(ticker: str, value: float) -> str:
    return FinancialExtraction(
        company_ticker=ticker,
        fiscal_year=2024,
        primary_period_label="31/12/2024",
        statement_type=StatementType.BALANCE_SHEET,
        currency_unit=CurrencyUnit.BILLION_VND,
        line_items=[
            FinancialLineItem(
                code="270",
                label_vi="TỔNG CỘNG TÀI SẢN",
                period_label="31/12/2024",
                value=value,
                is_total_row=True,
            )
        ],
        reported_totals=ReportedTotals(
            total_assets=value, total_liabilities_and_equity=value
        ),
    ).model_dump_json()


def _build_test_app(
    tmp_path: Path,
    *,
    demo_mode: bool = False,
    demo_admin_key: str = "",
    demo_rate_limit_rpm: int = 10,
    redis_up: bool = True,
) -> tuple[
    TestClient,
    list[tuple[str, IngestRequest]],
    list[RecordedSpan],
    JobStateStore,
    dict[str, int],
]:
    qdrant = QdrantManager(url=":memory:")
    qdrant.ensure_ocr_collection(quantization="none")
    enc = _DeterministicEncoder()
    vec_list = enc.encode(["seed"])[0].tolist()
    qdrant.upsert_ocr_chunks(
        [
            (
                "vnm-1",
                vec_list,
                OcrChunkPayload(
                    doc_id="VNM_2024_AR",
                    ticker="VNM",
                    fiscal_year=2024,
                    page_num=10,
                    chunk_index=0,
                    has_table=True,
                    statement_type="balance_sheet",
                    text_markdown="| Chỉ tiêu | 31/12/2024 |\n| TỔNG CỘNG TÀI SẢN VNM | 52,000 |",
                ),
            ),
            (
                "hpg-1",
                vec_list,
                OcrChunkPayload(
                    doc_id="HPG_2024_AR",
                    ticker="HPG",
                    fiscal_year=2024,
                    page_num=12,
                    chunk_index=0,
                    has_table=True,
                    statement_type="balance_sheet",
                    text_markdown="| Chỉ tiêu | 31/12/2024 |\n| TỔNG CỘNG TÀI SẢN HPG | 188,000 |",
                ),
            ),
        ]
    )

    fake_redis = _FakeRediSearchRedis()
    if not redis_up:
        fake_redis.ping = lambda: False  # type: ignore[method-assign]
    semantic_cache = RedisSemanticCache(fake_redis)  # type: ignore[arg-type]
    job_store = JobStateStore(_FakeJobRedis())  # type: ignore[arg-type]
    enqueued: list[tuple[str, IngestRequest]] = []
    vllm_counter = {"calls": 0}

    def vllm_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200, text="ok")
        vllm_counter["calls"] += 1
        body = json.loads(request.content.decode("utf-8"))
        prompt_text = str(body["messages"][0]["content"])
        if "ticker=HPG" in prompt_text or "của HPG" in prompt_text:
            out_json = _extraction_json("HPG", 188_000.0)
        else:
            out_json = _extraction_json("VNM", 52_000.0)
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"role": "assistant", "content": out_json}}],
                "usage": {"prompt_tokens": 250, "completion_tokens": 140},
            },
        )

    settings = GatewaySettings(
        vllm_base_url="http://mock-vllm.local:8000/v1",
        colpali_encoder_url="",
        preload_encoder=False,
        gateway_api_cache_db=str(tmp_path / "gw_api_cache.sqlite"),
        demo_mode=demo_mode,
        demo_admin_key=demo_admin_key,
        demo_rate_limit_rpm=demo_rate_limit_rpm,
        data_root="data",
    )
    (tmp_path / "data" / "sample_fixtures").mkdir(parents=True, exist_ok=True)
    (tmp_path / "data" / "sample_fixtures" / "valid.pdf").write_bytes(b"%PDF-1.7 test")

    sink: list[RecordedSpan] = []
    router = ModelRouter(
        settings=settings,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(vllm_handler)),
        repo_root=tmp_path,
    )
    runtime = GatewayRuntime(
        settings=settings,
        qdrant=qdrant,
        semantic_cache=semantic_cache,
        job_store=job_store,
        normalizer=QueryNormalizer(),
        encoder=ThreadSafeQueryEncoder(enc),
        router=router,
        tracer=GatewayTracer(record_sink=sink),
        enqueue_fn=lambda jid, req: (enqueued.append((jid, req)), jid)[1],
        git_commit="testsha",
        repo_root=tmp_path,
    )
    app = create_app(settings=settings, runtime=runtime)
    return TestClient(app), enqueued, sink, job_store, vllm_counter


def test_health_ok_and_degraded(tmp_path: Path) -> None:
    client, _, _, _, _ = _build_test_app(tmp_path, redis_up=True)
    with client:
        resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body == {
        "status": "ok",
        "qdrant": "up",
        "redis": "up",
        "vllm_configured": True,
        "git_commit": "testsha",
    }

    client_deg, _, _, _, _ = _build_test_app(tmp_path, redis_up=False)
    with client_deg:
        resp_deg = client_deg.get("/health")
    assert resp_deg.status_code == 200
    assert resp_deg.json()["status"] == "degraded"
    assert resp_deg.json()["redis"] == "down"


def test_ingest_queue_path_traversal_and_vision_503(tmp_path: Path) -> None:
    client, enqueued, _, job_store, _ = _build_test_app(tmp_path)
    with client:
        ok = client.post(
            "/v1/ingest",
            json={
                "doc_id": "VNM_2024_AR",
                "ticker": "vnm",
                "fiscal_year": 2024,
                "file_uri": "data/sample_fixtures/valid.pdf",
                "pipeline": "ocr",
            },
        )
        assert ok.status_code == 202
        data = ok.json()
        assert data["status"] == "queued"
        assert data["pipeline"] == "ocr"
        assert len(enqueued) == 1

        job_resp = client.get(f"/v1/jobs/{data['job_id']}")
        assert job_resp.status_code == 200
        assert job_resp.json()["status"] == "queued"

        # Mark job succeeded and re-poll
        job_store.mark_succeeded(data["job_id"], chunks_indexed=14, elapsed_ms=320.5)
        job_done = client.get(f"/v1/jobs/{data['job_id']}")
        assert job_done.json()["status"] == "succeeded"
        assert job_done.json()["chunks_indexed"] == 14

        # Unknown job returns 404
        assert client.get("/v1/jobs/does-not-exist").status_code == 404

        # Path traversal rejected with 400
        bad_path = client.post(
            "/v1/ingest",
            json={
                "doc_id": "EVIL",
                "ticker": "VNM",
                "fiscal_year": 2024,
                "file_uri": "../../etc/passwd",
                "pipeline": "ocr",
            },
        )
        assert bad_path.status_code == 400

        # Vision pipeline without COLPALI_ENCODER_URL MUST return explicit 503
        vis_ingest = client.post(
            "/v1/ingest",
            json={
                "doc_id": "VNM_VIS",
                "ticker": "VNM",
                "fiscal_year": 2024,
                "file_uri": "data/sample_fixtures/valid.pdf",
                "pipeline": "vision",
            },
        )
        assert vis_ingest.status_code == 503


def test_query_cache_lifecycle_cross_ticker_isolation_and_vision_503(tmp_path: Path) -> None:
    client, _, sink, _, vllm_counter = _build_test_app(tmp_path)
    with client:
        # Vision query with COLPALI_ENCODER_URL unset MUST return explicit 503
        vis_q = client.post(
            "/v1/query",
            json={"query": "Tổng tài sản VNM 2024?", "pipeline": "vision"},
        )
        assert vis_q.status_code == 503

        # 1st VNM query -> Cache MISS -> calls vLLM once -> stores in Redis Semantic Cache
        r1 = client.post(
            "/v1/query",
            json={"query": "Doanh thu và tổng tài sản năm 2024 của VNM là bao nhiêu?"},
        )
        assert r1.status_code == 200
        assert "X-Request-ID" in r1.headers
        b1 = r1.json()
        assert b1["routing"]["cache_hit"] is False
        assert b1["extraction"]["company_ticker"] == "VNM"
        assert b1["accounting_check"]["status"] == "verified"
        assert vllm_counter["calls"] == 1
        recorded_names = {s.name for s in sink}
        assert {
            SPAN_QUERY_NORMALIZE,
            SPAN_CACHE_LOOKUP,
            SPAN_RETRIEVAL_QDRANT,
            SPAN_LLM_VLLM,
            SPAN_VERIFY_ACCOUNTING,
        }.issubset(recorded_names)

        # 2nd VNM query -> Cache HIT -> ZERO vLLM call, $0 cost!
        r2 = client.post(
            "/v1/query",
            json={"query": "Tổng tài sản năm 2024 của Vinamilk là bao nhiêu?"},
        )
        assert r2.status_code == 200
        b2 = r2.json()
        assert b2["routing"]["cache_hit"] is True
        assert b2["telemetry"]["cost_usd"] == 0.0
        assert b2["extraction"]["company_ticker"] == "VNM"
        assert vllm_counter["calls"] == 1

        # HPG query with IDENTICAL embedding vector MUST MISS VNM cache and return HPG!
        r3 = client.post(
            "/v1/query",
            json={"query": "Doanh thu và tổng tài sản năm 2024 của HPG là bao nhiêu?"},
        )
        assert r3.status_code == 200
        b3 = r3.json()
        assert b3["routing"]["cache_hit"] is False
        assert b3["extraction"]["company_ticker"] == "HPG"
        assert all(c["ticker"] == "HPG" for c in b3["citations"])
        assert vllm_counter["calls"] == 2


def test_demo_mode_guards_ingest_key_and_rate_limit(tmp_path: Path) -> None:
    client, _, _, _, _ = _build_test_app(
        tmp_path, demo_mode=True, demo_admin_key="secret-demo-key", demo_rate_limit_rpm=2
    )
    with client:
        r_forbid = client.post(
            "/v1/ingest",
            json={
                "doc_id": "VNM_1",
                "ticker": "VNM",
                "fiscal_year": 2024,
                "file_uri": "data/sample_fixtures/valid.pdf",
                "pipeline": "ocr",
            },
        )
        assert r_forbid.status_code == 403

        r_ok = client.post(
            "/v1/ingest",
            headers={"X-Demo-Admin-Key": "secret-demo-key"},
            json={
                "doc_id": "VNM_1",
                "ticker": "VNM",
                "fiscal_year": 2024,
                "file_uri": "data/sample_fixtures/valid.pdf",
                "pipeline": "ocr",
            },
        )
        assert r_ok.status_code == 202

        assert client.post("/v1/query", json={"query": "VNM 2024?"}).status_code == 200
        assert client.post("/v1/query", json={"query": "VNM 2024?"}).status_code == 200
        assert client.post("/v1/query", json={"query": "VNM 2024?"}).status_code == 429


def test_worker_dlq_transition_after_3_retries_on_poisoned_pdf() -> None:
    fake_job_redis = _FakeJobRedis()
    store = JobStateStore(fake_job_redis)  # type: ignore[arg-type]
    req = IngestRequest(
        doc_id="POISON_DOC",
        ticker="VNM",
        fiscal_year=2024,
        file_uri="data/sample_fixtures/corrupted_poison.pdf",
        pipeline="ocr",
    )
    job_id = "job-poison-1"
    store.create_queued(job_id, req)

    def broken_processor(**_kwargs: Any) -> int:
        raise ValueError("Corrupted PDF binary header")

    payload = req.model_dump()
    for retry_num in range(3):
        outcome, chunks, err = execute_ingest_with_retry_policy(
            store=store,
            job_id=job_id,
            payload=payload,
            retry_num=retry_num,
            max_retries=3,
            processor=broken_processor,
        )
        assert outcome == "retry"
        assert chunks == 0
        assert err is not None

    # 4th attempt (retries == max_retries == 3) transitions deterministically into DLQ
    final_outcome, _, _ = execute_ingest_with_retry_policy(
        store=store,
        job_id=job_id,
        payload=payload,
        retry_num=3,
        max_retries=3,
        processor=broken_processor,
    )
    assert final_outcome == JobStatus.DLQ.value
    status_obj = store.get(job_id)
    assert status_obj is not None
    assert status_obj.status == JobStatus.DLQ
    assert status_obj.error is not None and "Corrupted PDF" in status_obj.error
    assert store.dlq_length() == 1
    assert len(fake_job_redis.lists[DLQ_LIST_KEY]) == 1


def test_summarize_loadtest_rejects_mock_or_leakage_and_emits_table4b(tmp_path: Path) -> None:
    off_path = tmp_path / "off.json"
    on_path = tmp_path / "on.json"
    leak_path = tmp_path / "leak.json"

    off_path.write_text(
        json.dumps(
            {
                "metrics": {
                    "http_reqs": {"values": {"count": 500, "rate": 8.33}},
                    "http_req_duration": {"values": {"med": 1420.5, "p(95)": 2890.2}},
                    "http_req_failed": {"values": {"rate": 0.0}},
                    "vus_max": {"values": {"max": 50}},
                    "cache_hit_rate": {"values": {"rate": 0.0}},
                    "fallback_rate": {"values": {"rate": 0.01}},
                    "tunnel_rtt_ms": {"values": {"med": 45.2}},
                    "vllm_inference_ms": {"values": {"med": 1310.0}},
                    "retrieval_ms": {"values": {"med": 24.5}},
                    "cross_ticker_leakage": {"values": {"count": 0}},
                    "cost_usd_total": {"values": {"count": 0.05}},
                }
            }
        ),
        encoding="utf-8",
    )
    on_path.write_text(
        json.dumps(
            {
                "metrics": {
                    "http_reqs": {"values": {"count": 2000, "rate": 33.33}},
                    "http_req_duration": {"values": {"med": 42.1, "p(95)": 1650.0}},
                    "http_req_failed": {"values": {"rate": 0.0}},
                    "vus_max": {"values": {"max": 50}},
                    "cache_hit_rate": {"values": {"rate": 0.72}},
                    "fallback_rate": {"values": {"rate": 0.005}},
                    "tunnel_rtt_ms": {"values": {"med": 44.8}},
                    "vllm_inference_ms": {"values": {"med": 1280.0}},
                    "retrieval_ms": {"values": {"med": 23.1}},
                    "cross_ticker_leakage": {"values": {"count": 0}},
                    "cost_usd_total": {"values": {"count": 0.056}},
                }
            }
        ),
        encoding="utf-8",
    )
    leak_path.write_text(
        json.dumps(
            {
                "metrics": {
                    "http_reqs": {"values": {"count": 100, "rate": 3.0}},
                    "cross_ticker_leakage": {"values": {"count": 2}},
                }
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="without a real live"):
        build_loadtest_report(
            cache_off_path=off_path,
            cache_on_path=on_path,
            mode="full",
            vllm_base_url="http://mock-vllm/v1",
            gpu_type="Colab-L4-24GB",
            dvc_data_hash="abc123",
        )

    with pytest.raises(ValueError, match="cross-ticker cache leakage"):
        build_loadtest_report(
            cache_off_path=off_path,
            cache_on_path=leak_path,
            mode="full",
            vllm_base_url="https://demo.trycloudflare.com/v1",
            gpu_type="Colab-L4-24GB",
            dvc_data_hash="abc123",
        )

    report, md = build_loadtest_report(
        cache_off_path=off_path,
        cache_on_path=on_path,
        mode="full",
        vllm_base_url="https://demo.trycloudflare.com/v1",
        gpu_type="Colab-L4-24GB",
        dvc_data_hash="f6a734d346570229",
    )
    assert report.provenance.mode == "full"
    assert report.metrics["cost_reduction_pct"] == 72.0
    assert "| Semantic Cache ON (Threshold 0.92, Pre-filtered) | 50 | `72.00%`" in md


def test_redis_factory_constructors_do_not_evaluate_non_generic_casts_at_runtime() -> None:
    """Regression test: `redis.Redis` is non-generic at runtime in redis-py 5.x."""
    store = JobStateStore.from_url("redis://127.0.0.1:6379/1")
    cache = RedisSemanticCache.from_url("redis://127.0.0.1:6379/0")
    assert store.client is not None
    assert cache.client is not None


def test_multi_ticker_comparison_bypasses_cache_and_restricts_qdrant_to_requested_tickers(
    tmp_path: Path,
) -> None:
    client, _, _, _, _ = _build_test_app(tmp_path)
    with client:
        # Insert an unrelated ticker 'ACB' that must NOT pollute a VNM vs HPG comparison
        rt = client.app.state.runtime  # type: ignore[union-attr]
        vec_list = rt.encoder._encoder.encode(["seed"])[0].tolist()
        rt.qdrant.upsert_ocr_chunks(
            [
                (
                    "acb-1",
                    vec_list,
                    OcrChunkPayload(
                        doc_id="ACB_2024_AR",
                        ticker="ACB",
                        fiscal_year=2024,
                        page_num=3,
                        chunk_index=0,
                        has_table=True,
                        statement_type="balance_sheet",
                        text_markdown="ACB unrelated chunk",
                    ),
                )
            ]
        )
        res = client.post(
            "/v1/query",
            json={"query": "So sánh doanh thu năm 2024 giữa VNM và HPG", "top_k": 5},
        )
        assert res.status_code == 200
        body = res.json()
        assert body["routing"]["cache_bypass"] is True
        assert body["routing"]["cache_hit"] is False
        cited_tickers = {c["ticker"] for c in body["citations"]}
        assert cited_tickers <= {"VNM", "HPG"}
        assert "ACB" not in cited_tickers


def test_native_web_ui_routes_cors_and_dropdown_enriched_queries(tmp_path: Path) -> None:
    client, _, _, _, _ = _build_test_app(tmp_path)
    with client:
        root_resp = client.get("/")
        assert root_resp.status_code == 200
        assert "text/html" in root_resp.headers["content-type"]
        assert "Be+Vietnam+Pro" in root_resp.text
        assert "/ui/styles.css?v=0.6.0" in root_resp.text
        assert "/ui/app.js?v=0.6.0" in root_resp.text
        assert 'class="skip-link"' in root_resp.text

        css_resp = client.get("/ui/styles.css")
        assert css_resp.status_code == 200
        assert "Be Vietnam Pro" in css_resp.text
        assert "tabular-nums" in css_resp.text
        assert "text-wrap: balance" in css_resp.text

        js_resp = client.get("/ui/app.js")
        assert js_resp.status_code == 200
        assert "AbortController" in js_resp.text
        assert "\\uFEFF" in js_resp.text
        assert "buildFollowUpSuggestions" in js_resp.text

        # Wildcard CORS keeps allow_credentials=False
        preflight = client.options(
            "/v1/query",
            headers={
                "Origin": "https://example.com",
                "Access-Control-Request-Method": "POST",
            },
        )
        assert preflight.status_code == 200
        assert preflight.headers.get("access-control-allow-credentials") != "true"

    # Verify dropdown-enriched natural query parses cleanly via QueryNormalizer (incl. VND cue)
    norm = QueryNormalizer()
    res_vnd = norm.normalize("Tổng doanh thu môi giới là bao nhiêu? (mã VND năm 2024)")
    assert res_vnd.tickers == ["VND"]
    assert res_vnd.years == [2024]
    assert res_vnd.cache_bypass is False

    res_unit = norm.normalize("Doanh thu của Vinamilk năm 2024 tính theo tỷ VND là bao nhiêu?")
    assert res_unit.tickers == ["VNM"]
    assert res_unit.years == [2024]
    assert res_unit.cache_bypass is False



