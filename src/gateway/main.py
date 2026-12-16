"""FastAPI AI Gateway (:8080) — /health, /v1/ingest, /v1/jobs/{job_id}, /v1/query."""

from __future__ import annotations

import asyncio
import json
import logging
import subprocess
import threading
import time
import uuid
from collections import defaultdict, deque
from collections.abc import AsyncIterator, Callable, Sequence
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import redis
from fastapi import FastAPI, Header, HTTPException, Request, Response, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from src.contracts.accounting_verifier import AccountingCheckStatus
from src.contracts.api import (
    Citation,
    HealthResponse,
    IngestRequest,
    IngestResponse,
    JobStatus,
    JobStatusResponse,
    QueryRequest,
    QueryResponse,
    RoutingMetadata,
    TelemetryMetadata,
)
from src.contracts.constants import (
    SPAN_CACHE_LOOKUP,
    SPAN_QUERY_NORMALIZE,
    SPAN_RETRIEVAL_QDRANT,
)
from src.contracts.provenance import normalize_cross_platform_path
from src.contracts.query_normalizer import QueryNormalizer
from src.gateway.config import GatewaySettings
from src.gateway.router import ModelRouter, UpstreamUnavailableError
from src.gateway.semantic_cache import RedisSemanticCache
from src.gateway.tracing import GatewayTracer
from src.ingestion.worker import (
    JobStateStore,
    build_celery_app,
    enqueue_ingest_job,
)
from src.vectorstore.qdrant_manager import QdrantManager, RetrievalHit

logger = logging.getLogger("findoc.gateway.api")
UI_DIR = Path(__file__).resolve().parent / "ui"


def _detect_git_commit(configured: str = "") -> str:
    if configured.strip() and configured.strip().lower() != "unknown":
        return configured.strip()
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2,
        ).strip()
        return sha or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


class ThreadSafeQueryEncoder:
    """Thread-safe zero-PyTorch ONNX INT8 query encoder wrapper safe under 50 concurrent VUs."""

    def __init__(self, encoder: Any | None = None) -> None:
        self._encoder = encoder
        self._lock = threading.Lock()

    def ensure_loaded(self) -> Any:
        if self._encoder is None:
            with self._lock:
                if self._encoder is None:
                    from src.vectorstore.bge_onnx_encoder import BgeM3OnnxEncoder

                    self._encoder = BgeM3OnnxEncoder(intra_op_threads=4)
        return self._encoder

    def _encode_sync(self, text: str) -> np.ndarray:
        enc = self.ensure_loaded()
        with self._lock:
            vecs = enc.encode([text], batch_size=1)
        return np.asarray(vecs[0], dtype=np.float32)

    async def encode_query(self, text: str) -> np.ndarray:
        return await asyncio.to_thread(self._encode_sync, text)


class _SlidingWindowRateLimiter:
    """In-memory per-IP RPM limiter activated strictly when `DEMO_MODE=true`."""

    def __init__(self, max_rpm: int) -> None:
        self.max_rpm = max(1, max_rpm)
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, client_ip: str) -> bool:
        now = time.monotonic()
        cutoff = now - 60.0
        with self._lock:
            q = self._hits[client_ip]
            while q and q[0] < cutoff:
                q.popleft()
            if len(q) >= self.max_rpm:
                return False
            q.append(now)
            return True


class GatewayRuntime:
    """Injectable dependency bundle attached to `app.state.runtime`."""

    def __init__(
        self,
        *,
        settings: GatewaySettings,
        qdrant: QdrantManager,
        semantic_cache: RedisSemanticCache,
        job_store: JobStateStore,
        normalizer: QueryNormalizer,
        encoder: ThreadSafeQueryEncoder,
        router: ModelRouter,
        tracer: GatewayTracer,
        enqueue_fn: Callable[[str, IngestRequest], str],
        git_commit: str | None = None,
        repo_root: Path | None = None,
    ) -> None:
        self.settings = settings
        self.qdrant = qdrant
        self.semantic_cache = semantic_cache
        self.job_store = job_store
        self.normalizer = normalizer
        self.encoder = encoder
        self.router = router
        self.tracer = tracer
        self.enqueue_fn = enqueue_fn
        self.git_commit = git_commit or _detect_git_commit(settings.git_commit)
        self.repo_root = (repo_root or Path.cwd()).resolve()
        self.rate_limiter = _SlidingWindowRateLimiter(settings.demo_rate_limit_rpm)


def _validate_ingest_file_uri(file_uri: str, *, repo_root: Path, data_root: str) -> str:
    """Prevent path traversal outside workspace `data/` directory on `POST /v1/ingest`."""
    normalized = normalize_cross_platform_path(file_uri)
    if normalized.is_absolute():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="file_uri must be a relative path inside the data/ directory.",
        )
    allowed_base = (repo_root / data_root).resolve()
    target = (repo_root / normalized).resolve()
    try:
        target.relative_to(allowed_base)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"file_uri '{file_uri}' escapes allowed '{data_root}/' root.",
        ) from exc
    return normalized.as_posix()


def _hits_to_citations(hits: Sequence[RetrievalHit]) -> list[Citation]:
    citations: list[Citation] = []
    for hit in hits:
        p = hit.payload
        citations.append(
            Citation(
                doc_id=str(p.get("doc_id") or "unknown"),
                ticker=str(p.get("ticker") or "UNKNOWN").upper(),
                fiscal_year=int(p.get("fiscal_year") or 0),
                page_num=int(p.get("page_num") or 0),
                score=round(float(hit.score), 6),
            )
        )
    return citations


async def _encode_colpali_remote(
    *,
    colpali_url: str,
    query: str,
    http_client: httpx.AsyncClient,
) -> list[list[float]]:
    endpoint = colpali_url.rstrip("/") + "/encode"
    try:
        resp = await http_client.post(endpoint, json={"query": query}, timeout=30.0)
        resp.raise_for_status()
        data = resp.json()
        vectors = data.get("embeddings") or data.get("multivector")
        if not isinstance(vectors, list) or not vectors:
            raise ValueError("Empty multivector response from ColPali encoder sidecar")
        return [[float(x) for x in row] for row in vectors]
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                "Vision pipeline ColPali query encoder sidecar is unreachable or failed "
                f"({endpoint}): {exc}. Refusing to mock vision embeddings."
            ),
        ) from exc


def _build_default_runtime(settings: GatewaySettings) -> GatewayRuntime:
    qdrant = QdrantManager(url=settings.qdrant_url, api_key=settings.qdrant_api_key)
    semantic_cache = RedisSemanticCache.from_url(
        settings.redis_url,
        threshold=settings.semantic_cache_threshold,
        ttl_seconds=settings.semantic_cache_ttl_seconds,
    )
    job_store = JobStateStore.from_url(settings.celery_broker_url)
    normalizer = QueryNormalizer()
    encoder = ThreadSafeQueryEncoder()
    router = ModelRouter(settings=settings)
    tracer = GatewayTracer(
        public_key=settings.langfuse_public_key,
        secret_key=settings.langfuse_secret_key,
        host=settings.langfuse_host,
    )
    celery_producer = build_celery_app(settings.celery_broker_url)

    def _enqueue(job_id: str, req: IngestRequest) -> str:
        return enqueue_ingest_job(
            celery_producer,
            job_id=job_id,
            doc_id=req.doc_id,
            ticker=req.ticker,
            fiscal_year=req.fiscal_year,
            file_uri=req.file_uri,
            pipeline=req.pipeline,
        )

    return GatewayRuntime(
        settings=settings,
        qdrant=qdrant,
        semantic_cache=semantic_cache,
        job_store=job_store,
        normalizer=normalizer,
        encoder=encoder,
        router=router,
        tracer=tracer,
        enqueue_fn=_enqueue,
    )


def create_app(
    *,
    settings: GatewaySettings | None = None,
    runtime: GatewayRuntime | None = None,
) -> FastAPI:
    """Build the FastAPI AI Gateway application with injectable runtime for tests."""
    active_settings = settings or (runtime.settings if runtime is not None else GatewaySettings())

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI) -> AsyncIterator[None]:
        rt = runtime if runtime is not None else _build_default_runtime(active_settings)
        app_instance.state.runtime = rt
        try:
            await asyncio.to_thread(rt.semantic_cache.ensure_index)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Redis Semantic Cache index init deferred: %s", exc)
        if rt.settings.preload_encoder:
            try:
                await asyncio.to_thread(rt.encoder.ensure_loaded)
            except Exception as exc:  # noqa: BLE001
                logger.warning("BGE-M3 ONNX encoder preload skipped: %s", exc)
        try:
            yield
        finally:
            rt.tracer.flush()
            await rt.router.aclose()

    app = FastAPI(
        title="FinDoc-VLM AI Gateway",
        version="0.5.0",
        description="Multimodal Vietnamese Financial Document Intelligence & LLMOps Gateway",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=active_settings.cors_origins_list,
        allow_credentials=active_settings.cors_allow_credentials,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )
    if UI_DIR.is_dir():
        app.mount("/ui", StaticFiles(directory=str(UI_DIR)), name="ui")

    def _get_runtime(request: Request) -> GatewayRuntime:
        rt: GatewayRuntime = request.app.state.runtime
        return rt

    @app.get("/", include_in_schema=False)
    async def serve_web_ui() -> FileResponse:
        index_file = UI_DIR / "index.html"
        if not index_file.is_file():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Web UI bundle (src/gateway/ui/index.html) not found.",
            )
        return FileResponse(index_file, media_type="text/html; charset=utf-8")

    @app.get("/health", response_model=HealthResponse)
    async def health(request: Request) -> HealthResponse:
        rt = _get_runtime(request)

        def _check_qdrant() -> bool:
            try:
                rt.qdrant.client.get_collections()
                return True
            except Exception:  # noqa: BLE001
                return False

        qdrant_up, redis_up = await asyncio.gather(
            asyncio.to_thread(_check_qdrant),
            asyncio.to_thread(rt.semantic_cache.ping),
        )
        return HealthResponse(
            status="ok" if (qdrant_up and redis_up) else "degraded",
            qdrant="up" if qdrant_up else "down",
            redis="up" if redis_up else "down",
            vllm_configured=rt.settings.is_vllm_configured,
            git_commit=rt.git_commit,
        )

    @app.post(
        "/v1/ingest",
        response_model=IngestResponse,
        status_code=status.HTTP_202_ACCEPTED,
    )
    async def ingest_document(
        body: IngestRequest,
        request: Request,
        x_demo_admin_key: str | None = Header(default=None, alias="X-Demo-Admin-Key"),
    ) -> IngestResponse:
        rt = _get_runtime(request)
        if rt.settings.demo_mode:
            expected_key = rt.settings.demo_admin_key.strip()
            if not expected_key or x_demo_admin_key != expected_key:
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail="DEMO_MODE is enabled: valid X-Demo-Admin-Key header required.",
                )

        if body.pipeline == "vision" and not rt.settings.is_colpali_configured:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=(
                    "Vision ingestion requires a live GPU ColPali worker (`COLPALI_ENCODER_URL` "
                    "is unset). Refusing to mock vision embeddings."
                ),
            )

        safe_uri = _validate_ingest_file_uri(
            body.file_uri,
            repo_root=rt.repo_root,
            data_root=rt.settings.data_root,
        )
        safe_req = body.model_copy(
            update={"file_uri": safe_uri, "ticker": body.ticker.strip().upper()}
        )
        job_id = str(uuid.uuid4())
        await asyncio.to_thread(rt.job_store.create_queued, job_id, safe_req)
        await asyncio.to_thread(rt.enqueue_fn, job_id, safe_req)
        return IngestResponse(job_id=job_id, status=JobStatus.QUEUED, pipeline=safe_req.pipeline)

    @app.get("/v1/jobs/{job_id}", response_model=JobStatusResponse)
    async def get_job_status(job_id: str, request: Request) -> JobStatusResponse:
        rt = _get_runtime(request)
        job = await asyncio.to_thread(rt.job_store.get, job_id)
        if job is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Ingestion job '{job_id}' not found.",
            )
        return job

    @app.post("/v1/query", response_model=QueryResponse)
    async def query_documents(
        body: QueryRequest,
        request: Request,
        response: Response,
    ) -> QueryResponse:
        rt = _get_runtime(request)
        if rt.settings.demo_mode:
            xff = request.headers.get("x-forwarded-for", "").strip()
            client_ip = (
                xff.split(",")[0].strip()
                if xff
                else (request.client.host if request.client else "unknown")
            )
            if not rt.rate_limiter.allow(client_ip):
                raise HTTPException(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    detail=(
                        "DEMO_MODE rate limit exceeded "
                        f"({rt.settings.demo_rate_limit_rpm} req/min)."
                    ),
                )

        if body.pipeline == "vision" and not rt.settings.is_colpali_configured:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=(
                    "Pipeline 'vision' requires COLPALI_ENCODER_URL pointing to a live GPU "
                    "ColPali encoder sidecar. Refusing to mock multi-vector retrieval."
                ),
            )

        request_id = str(uuid.uuid4())
        response.headers["X-Request-ID"] = request_id
        t_start = time.perf_counter()

        with rt.tracer.start_query_trace(
            request_id=request_id,
            query=body.query,
            metadata={
                "pipeline": body.pipeline,
                "use_cache": body.use_cache,
                "extract_structured": body.extract_structured,
            },
        ) as trace:
            # 1. Mandatory QueryNormalizer BEFORE Semantic Cache lookup
            with trace.span(SPAN_QUERY_NORMALIZE) as norm_span:
                normalized = rt.normalizer.normalize(
                    body.query,
                    pipeline=body.pipeline,
                    explicit_ticker=body.ticker,
                    explicit_year=body.fiscal_year,
                )
                norm_span.set_attributes(
                    {
                        "tickers": normalized.tickers,
                        "years": normalized.years,
                        "quarters": normalized.quarters,
                        "cache_bypass": normalized.cache_bypass,
                        "cache_scope_key": normalized.cache_scope_key,
                    }
                )

            # Encode 1024-dim BGE-M3 ONNX INT8 query vector (canonicalizing aliases -> ticker)
            query_vec: np.ndarray | None = None
            need_dense_vec = body.pipeline == "ocr" or (
                body.use_cache and not normalized.cache_bypass
            )
            if need_dense_vec:
                embed_text = rt.normalizer.canonicalize_for_embedding(normalized.normalized_text)
                query_vec = await rt.encoder.encode_query(embed_text)

            # 2. Pre-filtered Redis Stack Semantic Cache lookup
            cache_hit_resp: QueryResponse | None = None
            with trace.span(SPAN_CACHE_LOOKUP) as cache_span:
                if not body.use_cache or normalized.cache_bypass or query_vec is None:
                    cache_span.set_attributes(
                        {
                            "cache_hit": False,
                            "similarity_score": None,
                            "cache_scope_key": "BYPASS" if normalized.cache_bypass else "DISABLED",
                        }
                    )
                else:
                    try:
                        lookup = await asyncio.to_thread(
                            rt.semantic_cache.lookup,
                            normalized=normalized,
                            query_vector=query_vec,
                            pipeline=body.pipeline,
                            extract_structured=body.extract_structured,
                        )
                    except (
                        redis.exceptions.ConnectionError,
                        redis.exceptions.TimeoutError,
                    ) as exc:
                        logger.warning(
                            "Transient Redis cache lookup error; treating as miss: %s", exc
                        )
                        cache_span.set_error(f"redis_transient_error: {exc}")
                        cache_span.set_attributes(
                            {
                                "cache_hit": False,
                                "similarity_score": None,
                                "cache_scope_key": normalized.cache_scope_key,
                            }
                        )
                    else:
                        cache_span.set_attributes(
                            {
                                "cache_hit": lookup.hit,
                                "similarity_score": lookup.similarity_score,
                                "cache_scope_key": lookup.scope_key,
                                "latency_ms": lookup.latency_ms,
                            }
                        )
                        if lookup.hit and lookup.cached_response is not None:
                            cache_hit_resp = lookup.cached_response

            if cache_hit_resp is not None:
                total_ms = round((time.perf_counter() - t_start) * 1000.0, 3)
                hit_response = cache_hit_resp.model_copy(
                    update={
                        "request_id": request_id,
                        "routing": cache_hit_resp.routing.model_copy(
                            update={"cache_hit": True, "cache_bypass": False}
                        ),
                        "telemetry": TelemetryMetadata(
                            total_ms=total_ms,
                            retrieval_ms=0.0,
                            vllm_inference_ms=0.0,
                            tunnel_rtt_ms=0.0,
                            cost_usd=0.0,
                        ),
                    }
                )
                trace.update_trace(
                    output={"cache_hit": True, "model_used": hit_response.routing.model_used},
                    metadata={"cache_hit": True, "total_ms": total_ms, "cost_usd": 0.0},
                )
                return hit_response

            # 3. Vector Retrieval from Qdrant (strict ticker filter preserved)
            filter_ticker = normalized.tickers[0] if len(normalized.tickers) == 1 else None
            filter_tickers = normalized.tickers if len(normalized.tickers) > 1 else None
            filter_year = normalized.years[0] if len(normalized.years) == 1 else None
            collection_name = (
                rt.settings.qdrant_ocr_collection
                if body.pipeline == "ocr"
                else rt.settings.qdrant_vision_collection
            )

            t_ret = time.perf_counter()
            year_filter_relaxed = False
            with trace.span(SPAN_RETRIEVAL_QDRANT) as ret_span:
                if body.pipeline == "ocr":
                    assert query_vec is not None
                    hits = await asyncio.to_thread(
                        rt.qdrant.search_ocr,
                        query_vec.tolist(),
                        collection_name=collection_name,
                        top_k=body.top_k,
                        ticker=filter_ticker,
                        tickers=filter_tickers,
                        fiscal_year=filter_year,
                        quantization="scalar",
                    )
                    # If strict year misses (e.g. 2025 report holds 2024 comparative column),
                    # relax ONLY fiscal_year while keeping ticker filter STRICT!
                    if not hits and filter_year is not None and (filter_ticker or filter_tickers):
                        year_filter_relaxed = True
                        hits = await asyncio.to_thread(
                            rt.qdrant.search_ocr,
                            query_vec.tolist(),
                            collection_name=collection_name,
                            top_k=body.top_k,
                            ticker=filter_ticker,
                            tickers=filter_tickers,
                            fiscal_year=None,
                            quantization="scalar",
                        )
                    quant_mode = "scalar"
                else:
                    multi_vec = await _encode_colpali_remote(
                        colpali_url=rt.settings.colpali_encoder_url,
                        query=normalized.normalized_text,
                        http_client=rt.router.http_client,
                    )
                    hits = await asyncio.to_thread(
                        rt.qdrant.search_vision,
                        multi_vec,
                        collection_name=collection_name,
                        top_k=body.top_k,
                        ticker=filter_ticker,
                        tickers=filter_tickers,
                        fiscal_year=filter_year,
                    )
                    if not hits and filter_year is not None and (filter_ticker or filter_tickers):
                        year_filter_relaxed = True
                        hits = await asyncio.to_thread(
                            rt.qdrant.search_vision,
                            multi_vec,
                            collection_name=collection_name,
                            top_k=body.top_k,
                            ticker=filter_ticker,
                            tickers=filter_tickers,
                            fiscal_year=None,
                        )
                    quant_mode = "binary"

                retrieval_ms = round((time.perf_counter() - t_ret) * 1000.0, 3)
                top1_score = round(hits[0].score, 6) if hits else 0.0
                ret_span.set_attributes(
                    {
                        "collection": collection_name,
                        "pipeline_type": body.pipeline,
                        "top_k": body.top_k,
                        "returned_hits": len(hits),
                        "top1_score": top1_score,
                        "quantization_mode": quant_mode,
                        "filter_ticker": filter_ticker,
                        "filter_year": filter_year,
                        "year_filter_relaxed": year_filter_relaxed,
                        "latency_ms": retrieval_ms,
                    }
                )

            # 4. Model Router (vLLM primary + Python verify_accounting + guarded Gemini fallback)
            try:
                routed = await rt.router.route_and_generate(
                    query=normalized.normalized_text,
                    hits=hits,
                    pipeline=body.pipeline,
                    extract_structured=body.extract_structured,
                    trace=trace,
                )
            except UpstreamUnavailableError as exc:
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail=str(exc),
                ) from exc

            total_ms = round((time.perf_counter() - t_start) * 1000.0, 3)
            result = QueryResponse(
                request_id=request_id,
                answer=routed.answer,
                extraction=routed.extraction,
                accounting_check=routed.accounting_check,
                citations=_hits_to_citations(hits),
                routing=RoutingMetadata(
                    cache_hit=False,
                    cache_bypass=normalized.cache_bypass,
                    model_used=routed.model_used,
                    fallback_triggered=routed.fallback_triggered,
                    fallback_reason=routed.fallback_reason,
                ),
                telemetry=TelemetryMetadata(
                    total_ms=total_ms,
                    retrieval_ms=retrieval_ms,
                    vllm_inference_ms=routed.vllm_inference_ms,
                    tunnel_rtt_ms=routed.tunnel_rtt_ms,
                    cost_usd=routed.cost_usd,
                ),
            )

            # 5. Cache Write (skip on use_cache=False, cache_bypass, 0 citations, or mismatch)
            can_cache = (
                body.use_cache
                and not normalized.cache_bypass
                and query_vec is not None
                and len(result.citations) > 0
                and (
                    result.accounting_check is None
                    or result.accounting_check.status != AccountingCheckStatus.MISMATCH
                )
            )
            if can_cache:
                assert query_vec is not None
                try:
                    await asyncio.to_thread(
                        rt.semantic_cache.store,
                        normalized=normalized,
                        query_vector=query_vec,
                        response=result,
                        pipeline=body.pipeline,
                        extract_structured=body.extract_structured,
                        model_version=routed.model_used,
                    )
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Semantic cache write skipped: %s", exc)

            trace.update_trace(
                output={
                    "cache_hit": False,
                    "model_used": routed.model_used,
                    "fallback_triggered": routed.fallback_triggered,
                    "accounting_status": (
                        result.accounting_check.status.value
                        if result.accounting_check is not None
                        else None
                    ),
                },
                metadata={
                    "request_id": request_id,
                    "total_ms": total_ms,
                    "cost_usd": routed.cost_usd,
                    "cache_hit": False,
                },
            )
            logger.info(
                json.dumps(
                    {
                        "event": "gateway.query.complete",
                        "request_id": request_id,
                        "pipeline": body.pipeline,
                        "cache_hit": False,
                        "cache_bypass": normalized.cache_bypass,
                        "model_used": routed.model_used,
                        "fallback_triggered": routed.fallback_triggered,
                        "total_ms": total_ms,
                        "retrieval_ms": retrieval_ms,
                        "vllm_inference_ms": routed.vllm_inference_ms,
                        "tunnel_rtt_ms": routed.tunnel_rtt_ms,
                        "cost_usd": routed.cost_usd,
                    },
                    ensure_ascii=False,
                )
            )
            return result

    return app


app: FastAPI = create_app()
