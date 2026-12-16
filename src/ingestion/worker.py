"""Celery async OCR ingestion worker with exponential retry backoff and Redis DLQ."""

from __future__ import annotations

import json
import logging
import os
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import redis
from celery import Celery  # type: ignore[import-untyped]
from PIL import Image

from src.contracts.api import IngestRequest, JobStatus, JobStatusResponse, PipelineType
from src.contracts.constants import IMAGE_DPI, QDRANT_OCR_COLLECTION
from src.contracts.provenance import normalize_cross_platform_path
from src.ingestion.table_chunker import chunk_markdown_table_aware
from src.vectorstore.qdrant_manager import OcrChunkPayload, QdrantManager

logger = logging.getLogger("findoc.ingestion.worker")

INGEST_TASK_NAME = "findoc.ingest_document"
JOB_KEY_PREFIX = "findoc:job:"
DLQ_LIST_KEY = "findoc:dlq"
DEFAULT_MAX_RETRIES = 3

# Process-local singletons inside `--pool=solo --concurrency=1` worker to stay < 2048m RAM
# and reuse Redis/Qdrant connection pools cleanly across jobs without socket leaks.
_WORKER_EXTRACTOR: Any = None
_WORKER_ENCODER: Any = None
_WORKER_JOB_STORE: JobStateStore | None = None
_WORKER_QDRANT: QdrantManager | None = None


def _utc_now() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


class JobStateStore:
    """Redis DB 1 job lifecycle & DLQ store (NO TTL so `volatile-lru` never evicts job state)."""

    def __init__(self, redis_client: redis.Redis[str]) -> None:
        self.client = redis_client

    @classmethod
    def from_url(cls, broker_url: str, *, max_connections: int = 50) -> JobStateStore:
        pool = redis.ConnectionPool.from_url(
            broker_url,
            decode_responses=True,
            max_connections=max_connections,
            socket_timeout=5.0,
            socket_connect_timeout=5.0,
            health_check_interval=30,
        )
        client = cast("redis.Redis[str]", redis.Redis(connection_pool=pool))
        return cls(client)

    @staticmethod
    def job_key(job_id: str) -> str:
        return f"{JOB_KEY_PREFIX}{job_id}"

    def create_queued(self, job_id: str, request: IngestRequest) -> None:
        self.client.hset(
            self.job_key(job_id),
            mapping={
                "job_id": job_id,
                "status": JobStatus.QUEUED.value,
                "chunks_indexed": "0",
                "error": "",
                "elapsed_ms": "",
                "retries": "0",
                "doc_id": request.doc_id,
                "ticker": request.ticker.strip().upper(),
                "fiscal_year": str(request.fiscal_year),
                "file_uri": request.file_uri,
                "pipeline": request.pipeline,
                "updated_at_utc": _utc_now(),
            },
        )

    def mark_running(self, job_id: str, *, retries: int = 0) -> None:
        self.client.hset(
            self.job_key(job_id),
            mapping={
                "status": JobStatus.RUNNING.value,
                "retries": str(retries),
                "updated_at_utc": _utc_now(),
            },
        )

    def mark_retry_scheduled(
        self,
        job_id: str,
        *,
        error: str,
        retries: int,
        elapsed_ms: float,
    ) -> None:
        self.client.hset(
            self.job_key(job_id),
            mapping={
                "status": JobStatus.RUNNING.value,
                "error": error[:1000],
                "retries": str(retries),
                "elapsed_ms": f"{elapsed_ms:.3f}",
                "updated_at_utc": _utc_now(),
            },
        )

    def mark_succeeded(self, job_id: str, *, chunks_indexed: int, elapsed_ms: float) -> None:
        self.client.hset(
            self.job_key(job_id),
            mapping={
                "status": JobStatus.SUCCEEDED.value,
                "chunks_indexed": str(chunks_indexed),
                "error": "",
                "elapsed_ms": f"{elapsed_ms:.3f}",
                "updated_at_utc": _utc_now(),
            },
        )

    def mark_dlq(
        self,
        job_id: str,
        *,
        payload: dict[str, Any],
        error: str,
        retries: int,
        elapsed_ms: float,
    ) -> None:
        now = _utc_now()
        dlq_entry = json.dumps(
            {
                "job_id": job_id,
                "payload": payload,
                "error": error[:2000],
                "retries": retries,
                "elapsed_ms": round(elapsed_ms, 3),
                "failed_at_utc": now,
            },
            ensure_ascii=False,
        )
        pipe = self.client.pipeline(transaction=True)
        pipe.hset(
            self.job_key(job_id),
            mapping={
                "status": JobStatus.DLQ.value,
                "error": error[:1000],
                "retries": str(retries),
                "elapsed_ms": f"{elapsed_ms:.3f}",
                "updated_at_utc": now,
            },
        )
        pipe.rpush(DLQ_LIST_KEY, dlq_entry)
        pipe.execute()

    def get(self, job_id: str) -> JobStatusResponse | None:
        data = self.client.hgetall(self.job_key(job_id))
        if not data:
            return None
        raw_elapsed = data.get("elapsed_ms", "").strip()
        elapsed_val = float(raw_elapsed) if raw_elapsed else None
        raw_err = data.get("error", "").strip()
        return JobStatusResponse(
            job_id=job_id,
            status=JobStatus(data.get("status", JobStatus.QUEUED.value)),
            chunks_indexed=int(data.get("chunks_indexed", "0") or 0),
            error=raw_err or None,
            elapsed_ms=elapsed_val,
        )

    def dlq_length(self) -> int:
        return int(self.client.llen(DLQ_LIST_KEY))

    def peek_dlq(self, limit: int = 20) -> list[dict[str, Any]]:
        raw_items = self.client.lrange(DLQ_LIST_KEY, -max(1, limit), -1)
        out: list[dict[str, Any]] = []
        for item in raw_items:
            try:
                parsed = json.loads(item)
                if isinstance(parsed, dict):
                    out.append(parsed)
            except json.JSONDecodeError:
                continue
        return out


def build_celery_app(broker_url: str | None = None) -> Celery:
    """Create Celery app backed by Redis DB 1 with `acks_late` durability."""
    resolved_broker = (
        broker_url
        or os.environ.get("CELERY_BROKER_URL")
        or "redis://127.0.0.1:6379/1"
    ).strip()
    app = Celery("findoc_vlm", broker=resolved_broker, backend=resolved_broker)
    app.conf.update(
        task_serializer="json",
        accept_content=["json"],
        result_serializer="json",
        timezone="UTC",
        enable_utc=True,
        task_acks_late=True,
        task_reject_on_worker_lost=True,
        worker_prefetch_multiplier=1,
        broker_connection_retry_on_startup=True,
    )
    return app


celery_app: Celery = build_celery_app()


def enqueue_ingest_job(
    app: Celery,
    *,
    job_id: str,
    doc_id: str,
    ticker: str,
    fiscal_year: int,
    file_uri: str,
    pipeline: PipelineType,
) -> str:
    """Publish async ingestion task from Gateway (`envs/app/`) without importing Docling."""
    app.send_task(
        INGEST_TASK_NAME,
        kwargs={
            "job_id": job_id,
            "doc_id": doc_id,
            "ticker": ticker.strip().upper(),
            "fiscal_year": int(fiscal_year),
            "file_uri": file_uri,
            "pipeline": pipeline,
        },
        task_id=job_id,
    )
    return job_id


def _get_worker_job_store(broker_url: str) -> JobStateStore:
    global _WORKER_JOB_STORE
    if _WORKER_JOB_STORE is None:
        _WORKER_JOB_STORE = JobStateStore.from_url(broker_url)
    return _WORKER_JOB_STORE


def _get_worker_qdrant() -> QdrantManager:
    global _WORKER_QDRANT
    if _WORKER_QDRANT is None:
        _WORKER_QDRANT = QdrantManager()
    return _WORKER_QDRANT


def _get_worker_extractor() -> Any:
    global _WORKER_EXTRACTOR
    if _WORKER_EXTRACTOR is None:
        from src.ingestion.ocr_pipeline import DoclingOcrExtractor

        ocr_engine = os.environ.get("INGEST_OCR_ENGINE", "docling").strip().lower()
        mode: Any = ocr_engine if ocr_engine in ("auto", "docling", "paddle") else "docling"
        _WORKER_EXTRACTOR = DoclingOcrExtractor(engine=mode)
    return _WORKER_EXTRACTOR


def _get_worker_encoder() -> Any:
    global _WORKER_ENCODER
    if _WORKER_ENCODER is None:
        from src.ingestion.ocr_pipeline import build_dense_encoder

        # Default to `onnx_int8` inside CPU worker container so RSS stays safely under 2048m
        enc_mode = os.environ.get("INGEST_DENSE_ENCODER", "onnx_int8").strip().lower()
        resolved: Any = enc_mode if enc_mode in ("auto", "onnx_int8", "torch_fp16") else "onnx_int8"
        _WORKER_ENCODER = build_dense_encoder(resolved)
    return _WORKER_ENCODER


def process_ocr_ingest_job(
    *,
    doc_id: str,
    ticker: str,
    fiscal_year: int,
    file_uri: str,
    qdrant: QdrantManager | None = None,
    extractor: Any | None = None,
    encoder: Any | None = None,
    collection_name: str = QDRANT_OCR_COLLECTION,
    max_pages: int | None = None,
) -> int:
    """Parse a PDF or image via Docling + table chunking + BGE-M3 ONNX INT8 -> Qdrant."""
    from src.data.image_utils import render_pdf_pages

    src_path = normalize_cross_platform_path(file_uri)
    if not src_path.is_file():
        raise FileNotFoundError(f"Ingestion source file not found: {src_path}")
    if src_path.stat().st_size == 0:
        raise ValueError(f"Ingestion source file is empty (0 bytes): {src_path}")

    active_extractor = extractor if extractor is not None else _get_worker_extractor()
    active_encoder = encoder if encoder is not None else _get_worker_encoder()
    active_qdrant = qdrant if qdrant is not None else _get_worker_qdrant()
    active_qdrant.ensure_ocr_collection(collection_name=collection_name, quantization="scalar")

    ticker_clean = ticker.strip().upper()
    suffix = src_path.suffix.lower()

    with tempfile.TemporaryDirectory(prefix="findoc_ingest_") as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        page_entries: list[tuple[int, Path]] = []
        if suffix == ".pdf":
            rendered = render_pdf_pages(
                src_path,
                tmp_dir,
                dpi=IMAGE_DPI,
                max_pages=max_pages,
                prefix=doc_id,
            )
            if not rendered:
                raise ValueError(f"PDF rendered 0 pages: {src_path}")
            for row in rendered:
                page_entries.append((int(row["page_num"]), Path(row["image_path"])))
        elif suffix in (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"):
            with Image.open(src_path) as im:
                im.verify()
            page_entries.append((1, src_path))
        else:
            raise ValueError(f"Unsupported ingestion file format '{suffix}': {src_path}")

        chunk_texts: list[str] = []
        chunk_meta: list[tuple[str, OcrChunkPayload]] = []

        for page_num, img_path in page_entries:
            markdown, _engine_used = active_extractor.extract_markdown(img_path)
            blocks = chunk_markdown_table_aware(markdown)
            if not blocks:
                blocks = chunk_markdown_table_aware(f"{ticker_clean} {doc_id} page {page_num}")
            for c_idx, blk in enumerate(blocks):
                payload = OcrChunkPayload(
                    doc_id=doc_id,
                    ticker=ticker_clean,
                    fiscal_year=int(fiscal_year),
                    page_num=page_num,
                    chunk_index=c_idx,
                    pipeline_type="ocr",
                    has_table=blk.has_table,
                    statement_type=blk.statement_type,
                    text_markdown=blk.text,
                    record_id=f"{doc_id}::p{page_num}",
                    table_complexity="unknown",
                )
                chunk_texts.append(blk.text)
                chunk_meta.append((f"{doc_id}::p{page_num}::ocr::c{c_idx}", payload))

        if not chunk_texts:
            return 0

        vecs = active_encoder.encode(chunk_texts, batch_size=16)
        items = [
            (key, vec.tolist(), payload)
            for (key, payload), vec in zip(chunk_meta, vecs, strict=True)
        ]
        return active_qdrant.upsert_ocr_chunks(items, collection_name=collection_name)


def execute_ingest_with_retry_policy(
    *,
    store: JobStateStore,
    job_id: str,
    payload: dict[str, Any],
    retry_num: int,
    max_retries: int,
    processor: Any = process_ocr_ingest_job,
    started_at: float | None = None,
) -> tuple[str, int, str | None]:
    """Run one attempt of an ingestion job and apply exact `succeeded | retry | dlq` transitions."""
    t0 = started_at if started_at is not None else time.perf_counter()
    store.mark_running(job_id, retries=retry_num)
    try:
        pipeline = str(payload.get("pipeline") or "ocr")
        if pipeline != "ocr":
            raise RuntimeError(
                f"Worker only processes 'ocr' pipeline asynchronously; got '{pipeline}'. "
                "Configure COLPALI_ENCODER_URL for 'vision' GPU ingestion."
            )
        chunks_indexed = int(
            processor(
                doc_id=str(payload["doc_id"]),
                ticker=str(payload["ticker"]),
                fiscal_year=int(payload["fiscal_year"]),
                file_uri=str(payload["file_uri"]),
            )
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        store.mark_succeeded(job_id, chunks_indexed=chunks_indexed, elapsed_ms=elapsed_ms)
        return JobStatus.SUCCEEDED.value, chunks_indexed, None
    except Exception as exc:  # noqa: BLE001
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        err_msg = f"{type(exc).__name__}: {exc}"
        if retry_num < max_retries:
            store.mark_retry_scheduled(
                job_id,
                error=err_msg,
                retries=retry_num + 1,
                elapsed_ms=elapsed_ms,
            )
            return "retry", 0, err_msg

        store.mark_dlq(
            job_id,
            payload=payload,
            error=err_msg,
            retries=retry_num,
            elapsed_ms=elapsed_ms,
        )
        logger.error(
            "Job %s exhausted %d retries and moved to DLQ: %s",
            job_id,
            max_retries,
            err_msg,
        )
        return JobStatus.DLQ.value, 0, err_msg


@celery_app.task(  # type: ignore[untyped-decorator]
    bind=True,
    name=INGEST_TASK_NAME,
    max_retries=DEFAULT_MAX_RETRIES,
    acks_late=True,
    reject_on_worker_lost=True,
)
def ingest_document_task(
    self: Any,
    *,
    job_id: str,
    doc_id: str,
    ticker: str,
    fiscal_year: int,
    file_uri: str,
    pipeline: str = "ocr",
) -> dict[str, Any]:
    """Celery task entrypoint with exponential backoff retries (`max_retries=3`) and Redis DLQ."""
    broker_url = os.environ.get("CELERY_BROKER_URL", "redis://127.0.0.1:6379/1")
    store = _get_worker_job_store(broker_url)
    retry_num = int(getattr(self.request, "retries", 0) or 0)
    max_retries = int(getattr(self, "max_retries", DEFAULT_MAX_RETRIES) or DEFAULT_MAX_RETRIES)
    retry_base_s = float(os.environ.get("INGEST_RETRY_BASE_SECONDS", "2.0"))

    payload = {
        "doc_id": doc_id,
        "ticker": ticker,
        "fiscal_year": fiscal_year,
        "file_uri": file_uri,
        "pipeline": pipeline,
    }
    outcome, chunks_indexed, err_msg = execute_ingest_with_retry_policy(
        store=store,
        job_id=job_id,
        payload=payload,
        retry_num=retry_num,
        max_retries=max_retries,
    )
    if outcome == "retry":
        countdown = min(60.0, retry_base_s * float(2**retry_num))
        raise self.retry(exc=RuntimeError(err_msg or "Ingestion failed"), countdown=countdown)
    return {
        "job_id": job_id,
        "status": outcome,
        "chunks_indexed": chunks_indexed,
        "error": err_msg,
    }
