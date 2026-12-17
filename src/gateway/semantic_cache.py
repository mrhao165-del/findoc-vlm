"""Pre-filtered Redis Stack RediSearch Semantic Cache (docs/01-contracts.md)."""

from __future__ import annotations

import hashlib
import logging
import re
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import redis
from redis.commands.search.field import TagField, TextField, VectorField
from redis.commands.search.indexDefinition import IndexDefinition, IndexType
from redis.commands.search.query import Query
from redis.exceptions import ResponseError

from src.contracts.accounting_verifier import AccountingCheckStatus
from src.contracts.api import PipelineType, QueryResponse
from src.contracts.constants import (
    BGE_M3_EMBEDDING_DIM,
    REDIS_SEMANTIC_CACHE_INDEX,
    SEMANTIC_CACHE_THRESHOLD,
    SEMANTIC_CACHE_TTL_SECONDS,
)
from src.contracts.query_normalizer import NormalizedQuery

logger = logging.getLogger("findoc.gateway.semantic_cache")

CACHE_KEY_PREFIX = "findoc:semcache:"
_REQUIRED_INDEX_FIELDS = frozenset(
    {
        "ticker",
        "fiscal_year",
        "fiscal_quarter",
        "pipeline",
        "extract_structured",
        "model_version",
        "response_json",
        "query_embedding",
    }
)
_TAG_ESCAPE_RE = re.compile(r"([,\.<>{}\[\]\"':;!@#$%^&*()\-+=~\\|/\s])")


@dataclass(frozen=True, slots=True)
class CacheLookupResult:
    """Result of a pre-filtered Redis Semantic Cache lookup."""

    hit: bool
    bypassed: bool
    similarity_score: float | None
    scope_key: str
    latency_ms: float
    cached_response: QueryResponse | None = None
    model_version: str | None = None


def escape_redis_tag(value: str) -> str:
    """Escape special RediSearch TAG characters so filter queries stay syntactically valid."""
    return _TAG_ESCAPE_RE.sub(r"\\\1", value)


def normalize_tag_value(value: str | None, *, default: str = "ANY") -> str:
    """Return a non-empty TAG token (`default='ANY'` instead of empty string `''`)."""
    if value is None:
        return default
    cleaned = value.strip()
    return cleaned if cleaned else default


def vector_to_float32_bytes(vector: Sequence[float] | np.ndarray) -> bytes:
    """Serialize a 1024-dim embedding as L2-normalized little-endian FLOAT32 bytes."""
    arr = np.asarray(vector, dtype=np.float32).reshape(-1)
    if arr.shape[0] != BGE_M3_EMBEDDING_DIM:
        raise ValueError(
            f"Semantic cache requires {BGE_M3_EMBEDDING_DIM}-dim vector, got {arr.shape[0]}."
        )
    norm = float(np.linalg.norm(arr))
    if norm > 1e-12:
        arr = arr / norm
    return arr.astype("<f4", copy=False).tobytes()


def build_prefilter_query(
    *,
    ticker: str,
    fiscal_year: str,
    fiscal_quarter: str,
    pipeline: PipelineType,
    extract_structured: bool,
) -> str:
    """Build mandatory RediSearch pre-filter + KNN 1 cosine query (dialect 2)."""
    t_esc = escape_redis_tag(normalize_tag_value(ticker.upper(), default="UNKNOWN"))
    y_esc = escape_redis_tag(normalize_tag_value(fiscal_year, default="ANY"))
    q_esc = escape_redis_tag(normalize_tag_value(fiscal_quarter.upper(), default="ANY"))
    p_esc = escape_redis_tag(pipeline)
    s_esc = "true" if extract_structured else "false"
    return (
        f"(@ticker:{{{t_esc}}} @fiscal_year:{{{y_esc}}} @fiscal_quarter:{{{q_esc}}} "
        f"@pipeline:{{{p_esc}}} @extract_structured:{{{s_esc}}})"
        "=>[KNN 1 @query_embedding $vec AS vector_distance]"
    )


def _decode_str(raw: Any) -> str:
    if raw is None:
        return ""
    if isinstance(raw, bytes):
        return raw.decode("utf-8", errors="replace")
    return str(raw)


def _extract_index_field_names(info: dict[Any, Any]) -> set[str]:
    names: set[str] = set()
    attrs = info.get("attributes") or info.get(b"attributes") or []
    for attr in attrs:
        if isinstance(attr, dict):
            val = attr.get("attribute") or attr.get(b"attribute") or attr.get("identifier")
            if val is not None:
                names.add(_decode_str(val))
        elif isinstance(attr, (list, tuple)):
            for idx in range(0, len(attr) - 1, 2):
                k = _decode_str(attr[idx])
                if k in ("attribute", "identifier"):
                    names.add(_decode_str(attr[idx + 1]))
    return names


class RedisSemanticCache:
    """Pre-filtered RediSearch vector cache isolating ticker, year, quarter, pipeline & mode."""

    def __init__(
        self,
        redis_client: redis.Redis[bytes],
        *,
        index_name: str = REDIS_SEMANTIC_CACHE_INDEX,
        key_prefix: str = CACHE_KEY_PREFIX,
        threshold: float = SEMANTIC_CACHE_THRESHOLD,
        ttl_seconds: int = SEMANTIC_CACHE_TTL_SECONDS,
    ) -> None:
        self.client = redis_client
        self.index_name = index_name
        self.key_prefix = key_prefix
        self.threshold = threshold
        self.ttl_seconds = ttl_seconds
        self._index_ready = False

    @classmethod
    def from_url(
        cls,
        redis_url: str,
        *,
        index_name: str = REDIS_SEMANTIC_CACHE_INDEX,
        threshold: float = SEMANTIC_CACHE_THRESHOLD,
        ttl_seconds: int = SEMANTIC_CACHE_TTL_SECONDS,
        max_connections: int = 100,
    ) -> RedisSemanticCache:
        # Use binary-safe decode_responses=False so raw float32 vector blobs never fail UTF-8 decode
        pool = redis.ConnectionPool.from_url(
            redis_url,
            decode_responses=False,
            max_connections=max_connections,
            socket_timeout=5.0,
            socket_connect_timeout=5.0,
            health_check_interval=30,
        )
        client: redis.Redis[bytes] = redis.Redis(connection_pool=pool)
        return cls(
            client,
            index_name=index_name,
            threshold=threshold,
            ttl_seconds=ttl_seconds,
        )

    def ensure_index(self) -> None:
        """Create or upgrade RediSearch vector index `idx:findoc_semantic_cache` idempotently."""
        ft: Any = self.client.ft(self.index_name)
        try:
            info = ft.info()
            existing_fields = _extract_index_field_names(info)
            if _REQUIRED_INDEX_FIELDS.issubset(existing_fields):
                self._index_ready = True
                return
            logger.warning(
                "Recreating RediSearch index %s due to schema update (missing=%s)",
                self.index_name,
                sorted(_REQUIRED_INDEX_FIELDS - existing_fields),
            )
            ft.dropindex(delete_documents=True)
        except ResponseError as exc:
            msg = str(exc).lower()
            if "unknown command" in msg:
                raise RuntimeError(
                    "Connected Redis instance lacks RediSearch module (`FT.INFO` unsupported). "
                    "Use `redis/redis-stack-server` or Redis Cloud with RediSearch enabled."
                ) from exc
            if (
                "unknown index" not in msg
                and "no such index" not in msg
                and "index not found" not in msg
                and "search_index_not_found" not in msg
            ):
                raise

        schema = (
            TagField("ticker"),
            TagField("fiscal_year"),
            TagField("fiscal_quarter"),
            TagField("pipeline"),
            TagField("extract_structured"),
            TagField("model_version"),
            TextField("response_json"),
            VectorField(
                "query_embedding",
                "FLAT",
                {
                    "TYPE": "FLOAT32",
                    "DIM": BGE_M3_EMBEDDING_DIM,
                    "DISTANCE_METRIC": "COSINE",
                },
            ),
        )
        definition: Any = IndexDefinition(  # type: ignore[no-untyped-call]
            prefix=[self.key_prefix], index_type=IndexType.HASH
        )
        try:
            ft.create_index(fields=schema, definition=definition)
        except ResponseError as exc:
            if "already exists" not in str(exc).lower():
                raise
        self._index_ready = True

    def ping(self) -> bool:
        try:
            return bool(self.client.ping())
        except Exception:  # noqa: BLE001
            return False

    @staticmethod
    def _scope_fields(
        normalized: NormalizedQuery,
        *,
        pipeline: PipelineType,
        extract_structured: bool,
    ) -> tuple[str, str, str, str, str]:
        ticker = normalized.tickers[0].upper()
        fiscal_year = normalize_tag_value(normalized.fiscal_year_tag, default="ANY")
        fiscal_quarter = normalize_tag_value(normalized.fiscal_quarter_tag.upper(), default="ANY")
        structured_tag = "true" if extract_structured else "false"
        scope_key = f"{ticker}:{fiscal_year}:{fiscal_quarter}:{pipeline}:{structured_tag}"
        return ticker, fiscal_year, fiscal_quarter, structured_tag, scope_key

    def lookup(
        self,
        *,
        normalized: NormalizedQuery,
        query_vector: Sequence[float] | np.ndarray,
        pipeline: PipelineType,
        extract_structured: bool,
    ) -> CacheLookupResult:
        """Run pre-filtered KNN lookup; returns miss/bypass cleanly without cross-ticker leakage."""
        t0 = time.perf_counter()
        if normalized.cache_bypass or len(normalized.tickers) != 1:
            return CacheLookupResult(
                hit=False,
                bypassed=True,
                similarity_score=None,
                scope_key="BYPASS",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            )

        if not self._index_ready:
            self.ensure_index()

        ticker, fiscal_year, fiscal_quarter, structured_tag, scope_key = self._scope_fields(
            normalized, pipeline=pipeline, extract_structured=extract_structured
        )
        filter_expr = build_prefilter_query(
            ticker=ticker,
            fiscal_year=fiscal_year,
            fiscal_quarter=fiscal_quarter,
            pipeline=pipeline,
            extract_structured=extract_structured,
        )
        vec_bytes = vector_to_float32_bytes(query_vector)
        query_obj = (
            Query(filter_expr)
            .sort_by("vector_distance")
            .return_fields(
                "ticker",
                "fiscal_year",
                "fiscal_quarter",
                "pipeline",
                "extract_structured",
                "model_version",
                "response_json",
                "vector_distance",
            )
            .paging(0, 1)
            .dialect(2)
        )

        ft: Any = self.client.ft(self.index_name)
        try:
            res = ft.search(query_obj, query_params={"vec": vec_bytes})
        except ResponseError as exc:
            if "no such index" in str(exc).lower() or "unknown index" in str(exc).lower():
                self._index_ready = False
                self.ensure_index()
                res = ft.search(query_obj, query_params={"vec": vec_bytes})
            else:
                raise

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        docs = getattr(res, "docs", None) or []
        if not docs:
            return CacheLookupResult(
                hit=False,
                bypassed=False,
                similarity_score=None,
                scope_key=scope_key,
                latency_ms=elapsed_ms,
            )

        doc = docs[0]
        raw_dist = _decode_str(getattr(doc, "vector_distance", "1.0"))
        try:
            distance = float(raw_dist)
        except ValueError:
            distance = 1.0
        similarity = max(0.0, min(1.0, 1.0 - distance))

        # Defense-in-depth scope check in Python on top of RediSearch pre-filter
        doc_ticker = _decode_str(getattr(doc, "ticker", "")).upper()
        doc_year = _decode_str(getattr(doc, "fiscal_year", ""))
        doc_quarter = _decode_str(getattr(doc, "fiscal_quarter", "")).upper()
        doc_pipeline = _decode_str(getattr(doc, "pipeline", ""))
        doc_structured = _decode_str(getattr(doc, "extract_structured", ""))
        scope_matches = (
            doc_ticker == ticker
            and doc_year == fiscal_year
            and doc_quarter == fiscal_quarter
            and doc_pipeline == pipeline
            and doc_structured == structured_tag
        )
        if not scope_matches or similarity < self.threshold:
            return CacheLookupResult(
                hit=False,
                bypassed=False,
                similarity_score=round(similarity, 6),
                scope_key=scope_key,
                latency_ms=elapsed_ms,
            )

        raw_json = _decode_str(getattr(doc, "response_json", ""))
        if not raw_json:
            return CacheLookupResult(
                hit=False,
                bypassed=False,
                similarity_score=round(similarity, 6),
                scope_key=scope_key,
                latency_ms=elapsed_ms,
            )

        try:
            cached_resp = QueryResponse.model_validate_json(raw_json)
        except Exception:  # noqa: BLE001
            logger.warning("Corrupted cached QueryResponse JSON for scope %s; ignoring.", scope_key)
            return CacheLookupResult(
                hit=False,
                bypassed=False,
                similarity_score=round(similarity, 6),
                scope_key=scope_key,
                latency_ms=elapsed_ms,
            )

        return CacheLookupResult(
            hit=True,
            bypassed=False,
            similarity_score=round(similarity, 6),
            scope_key=scope_key,
            latency_ms=elapsed_ms,
            cached_response=cached_resp,
            model_version=_decode_str(getattr(doc, "model_version", "")) or None,
        )

    def store(
        self,
        *,
        normalized: NormalizedQuery,
        query_vector: Sequence[float] | np.ndarray,
        response: QueryResponse,
        pipeline: PipelineType,
        extract_structured: bool,
        model_version: str,
    ) -> bool:
        """Persist response to Redis with mandatory TTL (`volatile-lru` safe).

        Refuses writes on `cache_bypass=True` or `accounting_check.status == 'mismatch'`.
        """
        if normalized.cache_bypass or len(normalized.tickers) != 1:
            return False
        if (
            response.accounting_check is not None
            and response.accounting_check.status == AccountingCheckStatus.MISMATCH
        ):
            return False

        if not self._index_ready:
            self.ensure_index()

        ticker, fiscal_year, fiscal_quarter, structured_tag, scope_key = self._scope_fields(
            normalized, pipeline=pipeline, extract_structured=extract_structured
        )
        vec_bytes = vector_to_float32_bytes(query_vector)
        # Deterministic key prevents 50-VU cold-start stampede from writing N identical copies
        dedup_src = f"{scope_key}:{normalized.normalized_text.strip().lower()}"
        digest = hashlib.sha256(dedup_src.encode("utf-8")).hexdigest()[:24]
        key = f"{self.key_prefix}{digest}"
        mapping: Mapping[str | bytes, bytes | float | int | str] = {
            "ticker": ticker,
            "fiscal_year": fiscal_year,
            "fiscal_quarter": fiscal_quarter,
            "pipeline": pipeline,
            "extract_structured": structured_tag,
            "model_version": normalize_tag_value(model_version, default="unknown"),
            "response_json": response.model_dump_json(),
            "query_embedding": vec_bytes,
        }
        pipe = self.client.pipeline(transaction=True)
        pipe.hset(key, mapping=mapping)
        pipe.expire(key, self.ttl_seconds)
        pipe.execute()
        return True
