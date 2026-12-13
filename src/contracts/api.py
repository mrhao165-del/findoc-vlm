"""FastAPI REST & Async Job Pydantic contracts (docs/01-contracts.md#api-contract)."""

from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from src.contracts.accounting_verifier import AccountingCheckResult
from src.contracts.financial import FinancialExtraction

PipelineType = Literal["ocr", "vision"]


class JobStatus(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    DLQ = "dlq"


class HealthResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["ok", "degraded"]
    qdrant: Literal["up", "down"]
    redis: Literal["up", "down"]
    vllm_configured: bool
    git_commit: str


class IngestRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    doc_id: str = Field(..., min_length=1)
    ticker: str = Field(..., min_length=2, max_length=10)
    fiscal_year: int = Field(..., ge=1990, le=2035)
    file_uri: str = Field(..., min_length=1)
    pipeline: PipelineType = "ocr"


class IngestResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    job_id: str
    status: JobStatus = JobStatus.QUEUED
    pipeline: PipelineType


class JobStatusResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    job_id: str
    status: JobStatus
    chunks_indexed: int = 0
    error: str | None = None
    elapsed_ms: float | None = None


class QueryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(..., min_length=1)
    ticker: str | None = None
    fiscal_year: int | None = Field(default=None, ge=1990, le=2035)
    pipeline: PipelineType = "ocr"
    use_cache: bool = True
    top_k: int = Field(default=5, ge=1, le=50)
    extract_structured: bool = True


class Citation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    doc_id: str
    ticker: str
    fiscal_year: int
    page_num: int
    score: float


class RoutingMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid")

    cache_hit: bool
    cache_bypass: bool
    model_used: str
    fallback_triggered: bool
    fallback_reason: str | None = None


class TelemetryMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid")

    total_ms: float
    retrieval_ms: float
    vllm_inference_ms: float | None = None
    tunnel_rtt_ms: float | None = None
    cost_usd: float = 0.0


class QueryResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    request_id: str
    answer: str
    extraction: FinancialExtraction | None = None
    accounting_check: AccountingCheckResult | None = None
    citations: list[Citation] = Field(default_factory=list)
    routing: RoutingMetadata
    telemetry: TelemetryMetadata
