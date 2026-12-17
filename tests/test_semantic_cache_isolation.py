"""Tests proving strict Redis Semantic Cache isolation (VNM vs HPG, Q1 vs Q4, VND, mismatch)."""

from __future__ import annotations

import contextlib
import os
import re
from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest
import redis
from redis.exceptions import ResponseError

from src.contracts.accounting_verifier import AccountingCheckResult, AccountingCheckStatus
from src.contracts.api import Citation, QueryResponse, RoutingMetadata, TelemetryMetadata
from src.contracts.constants import BGE_M3_EMBEDDING_DIM
from src.contracts.query_normalizer import QueryNormalizer
from src.gateway.semantic_cache import (
    RedisSemanticCache,
    build_prefilter_query,
    normalize_tag_value,
    vector_to_float32_bytes,
)


def _unit_vec(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    vec = rng.standard_normal(BGE_M3_EMBEDDING_DIM).astype(np.float32)
    return vec / np.linalg.norm(vec)


def _sample_response(
    ticker: str,
    *,
    answer: str,
    accounting_status: AccountingCheckStatus = AccountingCheckStatus.VERIFIED,
) -> QueryResponse:
    return QueryResponse(
        request_id=f"req-{ticker.lower()}",
        answer=answer,
        extraction=None,
        accounting_check=AccountingCheckResult(
            status=accounting_status,
            checks_evaluated=["total_assets == total_liabilities_and_equity"]
            if accounting_status != AccountingCheckStatus.NOT_APPLICABLE
            else [],
            max_relative_error=0.0 if accounting_status == AccountingCheckStatus.VERIFIED else 0.12,
            details="unit test",
        ),
        citations=[
            Citation(
                doc_id=f"{ticker}_2024_AR",
                ticker=ticker,
                fiscal_year=2024,
                page_num=5,
                score=0.91,
            )
        ],
        routing=RoutingMetadata(
            cache_hit=False,
            cache_bypass=False,
            model_used="Heikapu/findoc-qwen2.5-vl-7b-sft-dpo-awq",
            fallback_triggered=False,
            fallback_reason=None,
        ),
        telemetry=TelemetryMetadata(
            total_ms=420.0,
            retrieval_ms=22.0,
            vllm_inference_ms=350.0,
            tunnel_rtt_ms=40.0,
            cost_usd=0.0001,
        ),
    )


@dataclass
class _FakeDoc:
    ticker: str
    fiscal_year: str
    fiscal_quarter: str
    pipeline: str
    extract_structured: str
    model_version: str
    response_json: str
    vector_distance: str


@dataclass
class _FakeSearchResult:
    docs: list[_FakeDoc]


class _FakeRediSearchRedis:
    """In-memory RediSearch double enforcing TAG pre-filtering + exact cosine KNN + TTL tracking."""

    _TAG_RE = re.compile(r"@(\w+):\{([^}]+)\}")

    def __init__(self, *, support_redisearch: bool = True) -> None:
        self.support_redisearch = support_redisearch
        self.indexes: dict[str, set[str]] = {}
        self.hashes: dict[str, dict[str, Any]] = {}
        self.ttls: dict[str, int] = {}

    def ping(self) -> bool:
        return True

    def pipeline(self, transaction: bool = True) -> _FakePipeline:
        return _FakePipeline(self)

    def ft(self, index_name: str) -> _FakeFT:
        return _FakeFT(self, index_name)


class _FakePipeline:
    def __init__(self, store: _FakeRediSearchRedis) -> None:
        self._store = store
        self._ops: list[tuple[str, Any]] = []

    def hset(self, key: str, mapping: dict[str, Any]) -> _FakePipeline:
        self._ops.append(("hset", (key, dict(mapping))))
        return self

    def expire(self, key: str, ttl: int) -> _FakePipeline:
        self._ops.append(("expire", (key, int(ttl))))
        return self

    def execute(self) -> list[Any]:
        out: list[Any] = []
        for op, args in self._ops:
            if op == "hset":
                key, mapping = args
                self._store.hashes[key] = mapping
                out.append(len(mapping))
            elif op == "expire":
                key, ttl = args
                self._store.ttls[key] = ttl
                out.append(True)
        self._ops.clear()
        return out


class _FakeFT:
    def __init__(self, store: _FakeRediSearchRedis, index_name: str) -> None:
        self._store = store
        self._index_name = index_name

    def info(self) -> dict[str, Any]:
        if not self._store.support_redisearch:
            raise ResponseError("ERR unknown command 'FT.INFO'")
        if self._index_name not in self._store.indexes:
            raise ResponseError("Unknown index name")
        return {"attributes": [{"attribute": f} for f in self._store.indexes[self._index_name]]}

    def dropindex(self, delete_documents: bool = False) -> None:
        self._store.indexes.pop(self._index_name, None)
        if delete_documents:
            self._store.hashes.clear()

    def create_index(self, *, fields: tuple[Any, ...], definition: Any) -> None:
        if not self._store.support_redisearch:
            raise ResponseError("ERR unknown command 'FT.CREATE'")
        self._store.indexes[self._index_name] = {f.name for f in fields}

    def search(self, query_obj: Any, *, query_params: dict[str, bytes]) -> _FakeSearchResult:
        q_str = query_obj.query_string()
        filters = {
            m.group(1): m.group(2).replace("\\", "")
            for m in _FakeRediSearchRedis._TAG_RE.finditer(q_str)
        }
        q_vec = np.frombuffer(query_params["vec"], dtype="<f4")
        candidates: list[tuple[float, dict[str, Any]]] = []
        for row in self._store.hashes.values():
            if any(str(row.get(k, "")) != v for k, v in filters.items()):
                continue
            d_vec = np.frombuffer(row["query_embedding"], dtype="<f4")
            cos_sim = float(np.dot(q_vec, d_vec))
            dist = max(0.0, 1.0 - cos_sim)
            candidates.append((dist, row))
        candidates.sort(key=lambda item: item[0])
        if not candidates:
            return _FakeSearchResult(docs=[])
        best_dist, best_row = candidates[0]
        return _FakeSearchResult(
            docs=[
                _FakeDoc(
                    ticker=str(best_row["ticker"]),
                    fiscal_year=str(best_row["fiscal_year"]),
                    fiscal_quarter=str(best_row["fiscal_quarter"]),
                    pipeline=str(best_row["pipeline"]),
                    extract_structured=str(best_row["extract_structured"]),
                    model_version=str(best_row["model_version"]),
                    response_json=str(best_row["response_json"]),
                    vector_distance=f"{best_dist:.8f}",
                )
            ]
        )


def test_prefilter_query_uses_explicit_any_tags_never_empty() -> None:
    assert normalize_tag_value(None) == "ANY"
    assert normalize_tag_value("") == "ANY"
    assert normalize_tag_value("   ") == "ANY"
    q = build_prefilter_query(
        ticker="vnm",
        fiscal_year="",
        fiscal_quarter="",
        pipeline="ocr",
        extract_structured=True,
    )
    assert "@ticker:{VNM}" in q
    assert "@fiscal_year:{ANY}" in q
    assert "@fiscal_quarter:{ANY}" in q
    assert "@pipeline:{ocr}" in q
    assert "@extract_structured:{true}" in q
    assert "=>[KNN 1 @query_embedding $vec AS vector_distance]" in q


def test_vnm_and_hpg_never_collide_even_at_cosine_1_0() -> None:
    fake_redis = _FakeRediSearchRedis()
    cache = RedisSemanticCache(fake_redis)  # type: ignore[arg-type]
    normalizer = QueryNormalizer()
    identical_vec = _unit_vec(7)

    norm_hpg = normalizer.normalize("Doanh thu năm 2024 của HPG là bao nhiêu?", pipeline="ocr")
    norm_vnm = normalizer.normalize("Doanh thu năm 2024 của VNM là bao nhiêu?", pipeline="ocr")
    assert norm_hpg.tickers == ["HPG"]
    assert norm_vnm.tickers == ["VNM"]

    stored = cache.store(
        normalized=norm_hpg,
        query_vector=identical_vec,
        response=_sample_response("HPG", answer="Doanh thu HPG 2024: 138,000 tỷ VND"),
        pipeline="ocr",
        extract_structured=True,
        model_version="qwen2.5-vl-7b-awq",
    )
    assert stored is True
    # Every stored key must carry explicit TTL (86400s) for `volatile-lru` safety
    assert len(fake_redis.ttls) == 1
    assert next(iter(fake_redis.ttls.values())) == 86_400

    # Same identical embedding (cosine == 1.00 > 0.95) for VNM MUST MISS!
    vnm_lookup = cache.lookup(
        normalized=norm_vnm,
        query_vector=identical_vec,
        pipeline="ocr",
        extract_structured=True,
    )
    assert vnm_lookup.hit is False
    assert vnm_lookup.bypassed is False

    # Identical query for HPG MUST HIT with cosine ~ 1.0
    hpg_lookup = cache.lookup(
        normalized=norm_hpg,
        query_vector=identical_vec,
        pipeline="ocr",
        extract_structured=True,
    )
    assert hpg_lookup.hit is True
    assert hpg_lookup.similarity_score is not None and hpg_lookup.similarity_score >= 0.999
    assert hpg_lookup.cached_response is not None
    assert "HPG" in hpg_lookup.cached_response.answer


def test_quarter_isolation_and_multi_quarter_bypass() -> None:
    fake_redis = _FakeRediSearchRedis()
    cache = RedisSemanticCache(fake_redis)  # type: ignore[arg-type]
    normalizer = QueryNormalizer()
    vec = _unit_vec(19)

    q1_norm = normalizer.normalize("Doanh thu quý 1 năm 2024 của Vinamilk là bao nhiêu?")
    q4_norm = normalizer.normalize("Doanh thu quý 4 năm 2024 của Vinamilk là bao nhiêu?")
    multi_q = normalizer.normalize("So sánh doanh thu quý 1 và quý 4 năm 2024 của Vinamilk")

    assert q1_norm.fiscal_quarter_tag == "Q1"
    assert q4_norm.fiscal_quarter_tag == "Q4"
    assert multi_q.cache_bypass is True

    assert cache.store(
        normalized=q1_norm,
        query_vector=vec,
        response=_sample_response("VNM", answer="Doanh thu Q1/2024 VNM: 14,112 tỷ"),
        pipeline="ocr",
        extract_structured=True,
        model_version="qwen2.5-vl-7b-awq",
    )
    q4_lookup = cache.lookup(
        normalized=q4_norm,
        query_vector=vec,
        pipeline="ocr",
        extract_structured=True,
    )
    assert q4_lookup.hit is False

    multi_lookup = cache.lookup(
        normalized=multi_q,
        query_vector=vec,
        pipeline="ocr",
        extract_structured=True,
    )
    assert multi_lookup.hit is False
    assert multi_lookup.bypassed is True


def test_vnd_blocklist_and_mismatch_never_cached() -> None:
    fake_redis = _FakeRediSearchRedis()
    cache = RedisSemanticCache(fake_redis)  # type: ignore[arg-type]
    normalizer = QueryNormalizer()
    vec = _unit_vec(31)

    norm_vnm = normalizer.normalize(
        "Doanh thu của Vinamilk năm 2024 tính theo tỷ VND là bao nhiêu?"
    )
    assert norm_vnm.tickers == ["VNM"]
    assert norm_vnm.cache_bypass is False

    # MISMATCH responses MUST NEVER be written to Semantic Cache
    stored_mismatch = cache.store(
        normalized=norm_vnm,
        query_vector=vec,
        response=_sample_response(
            "VNM",
            answer="Mismatch response",
            accounting_status=AccountingCheckStatus.MISMATCH,
        ),
        pipeline="ocr",
        extract_structured=True,
        model_version="qwen2.5-vl-7b-awq",
    )
    assert stored_mismatch is False
    assert len(fake_redis.hashes) == 0

    # NOT_APPLICABLE responses ARE allowed to be cached
    stored_na = cache.store(
        normalized=norm_vnm,
        query_vector=vec,
        response=_sample_response(
            "VNM",
            answer="Partial table VNM 2024",
            accounting_status=AccountingCheckStatus.NOT_APPLICABLE,
        ),
        pipeline="ocr",
        extract_structured=True,
        model_version="qwen2.5-vl-7b-awq",
    )
    assert stored_na is True
    assert len(fake_redis.hashes) == 1

    # Idempotent overwrite prevents duplicate Redis keys under 50-VU stampede
    assert cache.store(
        normalized=norm_vnm,
        query_vector=vec,
        response=_sample_response(
            "VNM",
            answer="Partial table VNM 2024",
            accounting_status=AccountingCheckStatus.NOT_APPLICABLE,
        ),
        pipeline="ocr",
        extract_structured=True,
        model_version="qwen2.5-vl-7b-awq",
    )
    assert len(fake_redis.hashes) == 1


def test_missing_redisearch_module_raises_explicit_error() -> None:
    fake_no_ft = _FakeRediSearchRedis(support_redisearch=False)
    cache = RedisSemanticCache(fake_no_ft)  # type: ignore[arg-type]
    with pytest.raises(RuntimeError, match="lacks RediSearch module"):
        cache.ensure_index()


def test_vector_serialization_validates_dim() -> None:
    with pytest.raises(ValueError, match="1024-dim"):
        vector_to_float32_bytes([0.1, 0.2, 0.3])


def test_ensure_index_handles_redis8_search_index_not_found() -> None:
    """Redis 8 / Redis Cloud returns `SEARCH_INDEX_NOT_FOUND Index not found: ...`."""

    class _Redis8FT:
        def __init__(self) -> None:
            self.created = False

        def info(self) -> dict[str, Any]:
            if not self.created:
                raise ResponseError("SEARCH_INDEX_NOT_FOUND Index not found: idx:test")
            return {
                "attributes": [
                    ["attribute", "ticker"],
                    ["attribute", "fiscal_year"],
                    ["attribute", "fiscal_quarter"],
                    ["attribute", "pipeline"],
                    ["attribute", "extract_structured"],
                    ["attribute", "model_version"],
                    ["attribute", "query_embedding"],
                ]
            }

        def create_index(self, *, fields: Any, definition: Any) -> None:
            _ = (fields, definition)
            self.created = True

    class _Redis8Client:
        def __init__(self) -> None:
            self._ft = _Redis8FT()

        def ft(self, index_name: str) -> _Redis8FT:
            _ = index_name
            return self._ft

    client = _Redis8Client()
    cache = RedisSemanticCache(client, index_name="idx:test")  # type: ignore[arg-type]
    cache.ensure_index()
    assert client._ft.created is True


def _live_redis_available(url: str) -> bool:
    try:
        client: redis.Redis[bytes] = redis.Redis.from_url(
            url, decode_responses=False, socket_connect_timeout=0.5, socket_timeout=0.5
        )
        return bool(client.ping())
    except Exception:  # noqa: BLE001
        return False


@pytest.mark.skipif(
    not _live_redis_available(os.environ.get("REDIS_URL", "redis://127.0.0.1:6379/0")),
    reason="Local Redis Stack not running; live RediSearch runs in Track 4B Docker gate",
)
def test_live_redis_stack_vnm_vs_hpg_isolation_and_ttl() -> None:
    """Real Redis Stack RediSearch integration test on an isolated temporary index."""
    url = os.environ.get("REDIS_URL", "redis://127.0.0.1:6379/0")
    raw_client: redis.Redis[bytes] = redis.Redis.from_url(url, decode_responses=False)
    test_idx = "idx:findoc_semantic_cache_pytest"
    test_prefix = "findoc:semcache_pytest:"
    cache = RedisSemanticCache(raw_client, index_name=test_idx, key_prefix=test_prefix)
    normalizer = QueryNormalizer()
    vec = _unit_vec(99)

    try:
        cache.ensure_index()
        norm_hpg = normalizer.normalize("Doanh thu năm 2024 của HPG là bao nhiêu?")
        norm_vnm = normalizer.normalize("Doanh thu năm 2024 của VNM là bao nhiêu?")

        assert cache.store(
            normalized=norm_hpg,
            query_vector=vec,
            response=_sample_response("HPG", answer="Doanh thu HPG 2024 thật từ Redis Stack"),
            pipeline="ocr",
            extract_structured=True,
            model_version="qwen2.5-vl-7b-awq",
        )

        # Verify TTL > 0 (compatible with `volatile-lru`)
        keys = list(raw_client.scan_iter(match=f"{test_prefix}*"))
        assert len(keys) == 1
        ttl = raw_client.ttl(keys[0])
        assert 0 < ttl <= 86_400

        # VNM with identical vector (cosine=1.0) MUST NOT hit HPG!
        vnm_res = cache.lookup(
            normalized=norm_vnm,
            query_vector=vec,
            pipeline="ocr",
            extract_structured=True,
        )
        assert vnm_res.hit is False

        # HPG with identical vector MUST HIT!
        hpg_res = cache.lookup(
            normalized=norm_hpg,
            query_vector=vec,
            pipeline="ocr",
            extract_structured=True,
        )
        assert hpg_res.hit is True
        assert hpg_res.similarity_score is not None and hpg_res.similarity_score >= 0.999
        assert hpg_res.cached_response is not None
        assert "HPG" in hpg_res.cached_response.answer
    finally:
        with contextlib.suppress(ResponseError):
            raw_client.ft(test_idx).dropindex(delete_documents=True)
