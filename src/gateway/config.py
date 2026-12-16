"""Environment-driven settings for the FinDoc-VLM FastAPI Gateway."""

from __future__ import annotations

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from src.contracts.constants import (
    DEFAULT_MAX_API_BUDGET_USD,
    GATEWAY_DEFAULT_PORT,
    QDRANT_OCR_COLLECTION,
    QDRANT_VISION_COLLECTION,
    RETRIEVAL_MIN_SCORE,
    SEMANTIC_CACHE_THRESHOLD,
    SEMANTIC_CACHE_TTL_SECONDS,
)


class GatewaySettings(BaseSettings):
    """Typed runtime configuration loaded from `.env` and container environment overrides."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
        populate_by_name=True,
    )

    gateway_port: int = Field(default=GATEWAY_DEFAULT_PORT, ge=1, le=65535)
    qdrant_url: str = Field(default="http://127.0.0.1:6333")
    qdrant_api_key: str = Field(default="")
    qdrant_ocr_collection: str = Field(default=QDRANT_OCR_COLLECTION)
    qdrant_vision_collection: str = Field(default=QDRANT_VISION_COLLECTION)

    redis_url: str = Field(default="redis://127.0.0.1:6379/0")
    celery_broker_url: str = Field(default="redis://127.0.0.1:6379/1")

    vllm_base_url: str = Field(default="http://127.0.0.1:8000/v1")
    vllm_api_key: str = Field(default="not-needed")
    vllm_model_name: str = Field(default="Heikapu/findoc-qwen2.5-vl-7b-sft-dpo-awq")
    vllm_timeout_seconds: float = Field(default=90.0, gt=0.0)
    vllm_max_tokens: int = Field(default=2048, ge=128, le=8192)
    colpali_encoder_url: str = Field(default="")

    gemini_api_key: str = Field(default="")
    gemini_fallback_model: str = Field(default="gemini-3.5-flash-lite")
    max_api_budget_usd: float = Field(default=DEFAULT_MAX_API_BUDGET_USD, ge=0.0)
    gateway_api_cache_db: str = Field(default="cache/gateway_api_responses.sqlite")

    semantic_cache_threshold: float = Field(default=SEMANTIC_CACHE_THRESHOLD, ge=0.0, le=1.0)
    semantic_cache_ttl_seconds: int = Field(default=SEMANTIC_CACHE_TTL_SECONDS, ge=1)
    retrieval_min_score: float = Field(default=RETRIEVAL_MIN_SCORE, ge=0.0, le=1.0)
    max_context_chars: int = Field(default=6000, ge=500, le=32000)

    langfuse_public_key: str = Field(default="")
    langfuse_secret_key: str = Field(default="")
    langfuse_host: str = Field(
        default="https://cloud.langfuse.com",
        validation_alias=AliasChoices("LANGFUSE_HOST", "LANGFUSE_BASE_URL", "langfuse_host"),
    )

    demo_mode: bool = Field(default=False)
    demo_admin_key: str = Field(default="")
    demo_rate_limit_rpm: int = Field(default=10, ge=1)
    cors_allow_origins: str = Field(default="*")

    preload_encoder: bool = Field(default=True)
    data_root: str = Field(default="data")
    health_probe_ttl_seconds: float = Field(default=10.0, ge=0.0)
    git_commit: str = Field(default="")

    @property
    def is_vllm_configured(self) -> bool:
        return bool(self.vllm_base_url.strip())

    @property
    def is_colpali_configured(self) -> bool:
        return bool(self.colpali_encoder_url.strip())

    @property
    def is_langfuse_configured(self) -> bool:
        return bool(self.langfuse_public_key.strip() and self.langfuse_secret_key.strip())

    @property
    def cors_origins_list(self) -> list[str]:
        origins = [item.strip() for item in self.cors_allow_origins.split(",") if item.strip()]
        return origins or ["*"]

    @property
    def cors_allow_credentials(self) -> bool:
        """Strictly keep credentials disabled when wildcard `*` origin is allowed (CORS spec)."""
        return "*" not in self.cors_origins_list

    @property
    def vllm_health_url(self) -> str:
        """Resolve vLLM `/health` URL at server origin root (stripping trailing `/v1`)."""
        base = self.vllm_base_url.strip().rstrip("/")
        if base.endswith("/v1"):
            base = base[:-3]
        return f"{base}/health"
