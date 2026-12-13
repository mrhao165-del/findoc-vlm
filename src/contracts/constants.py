"""Shared Single-Source-of-Truth constants locked in docs/01-contracts.md."""

from __future__ import annotations

# Image Resolution Parity Lock (training, ColPali indexing, Gateway, vLLM)
IMAGE_DPI: int = 150
VLM_MIN_PIXELS: int = 200_704  # 256 * 28 * 28
VLM_MAX_PIXELS: int = 1_003_520  # 1280 * 28 * 28

# Accounting & Routing Thresholds
ACCOUNTING_TOLERANCE_RATIO: float = 0.005  # +/- 0.5% rounding tolerance
SEMANTIC_CACHE_THRESHOLD: float = 0.92
SEMANTIC_CACHE_TTL_SECONDS: int = 86_400  # 24 hours
RETRIEVAL_MIN_SCORE: float = 0.35
DEFAULT_MAX_API_BUDGET_USD: float = 3.0

# Network Ports (Gateway :8080 strictly separated from vLLM :8000)
GATEWAY_DEFAULT_PORT: int = 8080
VLLM_DEFAULT_PORT: int = 8000

# Vector Store & Semantic Cache Identifiers
QDRANT_OCR_COLLECTION: str = "findoc_ocr_chunks"
QDRANT_VISION_COLLECTION: str = "findoc_vision_pages"
REDIS_SEMANTIC_CACHE_INDEX: str = "idx:findoc_semantic_cache"
BGE_M3_EMBEDDING_DIM: int = 1024
COLPALI_EMBEDDING_DIM: int = 128

# Ambiguous 3-letter VN stock tickers that collide with currencies/common words
AMBIGUOUS_TICKERS: frozenset[str] = frozenset(
    {
        "VND",
        "GAS",
        "CEO",
        "NET",
        "POW",
        "FIT",
        "NAV",
        "VIP",
        "ABS",
        "IMP",
        "PET",
        "SAM",
        "TCM",
        "HOT",
        "APP",
    }
)

# Standard Langfuse / OpenTelemetry span names (docs/01-contracts.md#observability-contract)
SPAN_ROOT_QUERY: str = "findoc.query"
SPAN_QUERY_NORMALIZE: str = "query.normalize"
SPAN_CACHE_LOOKUP: str = "cache.lookup"
SPAN_RETRIEVAL_QDRANT: str = "retrieval.qdrant"
SPAN_RERANK: str = "rerank"
SPAN_LLM_VLLM: str = "llm.vllm_generate"
SPAN_VERIFY_ACCOUNTING: str = "verify.accounting"
SPAN_FALLBACK_GEMINI: str = "fallback.gemini_api"
