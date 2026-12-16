# 01 — Contracts & Single Source of Truth

> **RULE:** Every service, training dataset, vLLM `response_format`, Qdrant collection, Redis cache, and Langfuse span MUST conform strictly to the schemas and constants in this file. Do NOT modify field names in code without updating this file first.

---

## 1. Shared Constants & Image Resolution Parity (`src/contracts/constants.py`) {#constants}

To prevent visual token drift and KV-cache OOM between training, ColPali indexing, Gateway preprocessing, and vLLM serving, ALL modules MUST import these exact constants:

```python
IMAGE_DPI: int = 150
VLM_MIN_PIXELS: int = 200_704      # 256 * 28 * 28 (prevents collapse on small cropped VietFinTab tables)
VLM_MAX_PIXELS: int = 1_003_520    # 1280 * 28 * 28 (bounds KV-cache on Colab L4 24GB at concurrency=32)

ACCOUNTING_TOLERANCE_RATIO: float = 0.005  # +/- 0.5% rounding tolerance
SEMANTIC_CACHE_THRESHOLD: float = 0.92
SEMANTIC_CACHE_TTL_SECONDS: int = 86_400   # 24 hours
```

**GPU Precision Contract:**
- **Colab T4 (Turing, compute capability 7.5):** MUST enforce `torch_dtype = torch.float16` or `INT4` quantization. NEVER enable `bfloat16` or `FP8` on T4.
- **Colab L4 / A100 (Ada / Ampere, compute capability >= 8.0):** Supports `bfloat16`, `AWQ`, and `FP8`.

---

## 2. Financial Extraction Schema & Deterministic Accounting Check (`src/contracts/financial.py`) {#financial-schema}

### 2.1 VLM Output Contract (What the Model Extracts)

The VLM extracts ONLY observed data from the document image/text. It MUST NOT self-report `accounting_check` pass/fail.

```python
from enum import Enum
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field


class StatementType(str, Enum):
    BALANCE_SHEET = "balance_sheet"
    INCOME_STATEMENT = "income_statement"
    CASH_FLOW = "cash_flow"
    INVOICE = "invoice"
    FINANCIAL_NOTE = "financial_note"
    OTHER = "other"


class CurrencyUnit(str, Enum):
    VND = "VND"
    THOUSAND_VND = "thousand_VND"
    MILLION_VND = "million_VND"
    BILLION_VND = "billion_VND"
    USD = "USD"
    UNKNOWN = "unknown"


class FinancialLineItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    code: str | None = Field(default=None, description="VAS accounting code, e.g. '100', '270', '01'")
    label_vi: str = Field(..., description="Original Vietnamese line item label")
    label_norm: str | None = Field(default=None, description="Normalized canonical key if mappable")
    period_label: str = Field(..., description="Reporting period column header, e.g. '2024', '31/12/2024', 'Q4/2024'")
    value: float | None = Field(default=None, description="Numeric value normalized to raw figure in currency_unit")
    is_total_row: bool = Field(default=False, description="True if row represents a subtotal or grand total")


class ReportedTotals(BaseModel):
    """Strongly-typed totals extracted STRICTLY from `primary_period_label` (never mixing prior/current year columns).
    Avoids free-form `dict[str, float]` so schema is 100% compatible with both OpenAI/vLLM `strict: True`
    (`additionalProperties: false`) AND Google Gemini `response_schema`, while eliminating VLM key-typo bugs.
    """
    model_config = ConfigDict(extra="forbid")

    total_assets: float | None = None
    total_liabilities_and_equity: float | None = None
    total_current_assets: float | None = None
    total_non_current_assets: float | None = None
    total_liabilities: float | None = None
    total_equity: float | None = None
    net_revenue: float | None = None
    cogs: float | None = None
    gross_profit: float | None = None
    beginning_cash: float | None = None
    net_cash_change: float | None = None
    ending_cash: float | None = None
    invoice_subtotal: float | None = None
    invoice_tax: float | None = None
    invoice_total: float | None = None


class FinancialExtraction(BaseModel):
    """Exact JSON Schema shared across:
    1) SFT/DPO target completions
    2) vLLM response_format={"type": "json_schema", ...} (via to_strict_json_schema)
    3) Gemini structured output baseline/fallback
    4) Independent Eval Harness (Field F1 / JSON Validity)
    """
    model_config = ConfigDict(extra="forbid")

    company_ticker: str | None = Field(default=None, description="3-letter VN stock ticker if present, e.g. 'VNM'")
    company_name: str | None = Field(default=None)
    fiscal_year: int | None = Field(default=None, ge=1990, le=2035)
    fiscal_period: str | None = Field(default=None, description="e.g. 'FY', 'Q1', 'Q2', 'Q3', 'Q4', '6M'")
    primary_period_label: str | None = Field(
        default=None,
        description="Most recent reporting period column header on the page (e.g. '31/12/2024' or 'Năm 2024')",
    )
    statement_type: StatementType
    currency_unit: CurrencyUnit
    is_partial_table: bool = Field(
        default=False,
        description="True if page appears to be a continuation or partial section of a multi-page table",
    )
    line_items: list[FinancialLineItem] = Field(default_factory=list)
    reported_totals: ReportedTotals = Field(
        default_factory=ReportedTotals,
        description="Grand totals extracted strictly from the `primary_period_label` column when present on page",
    )
```

### 2.2 Deterministic Verifier Contract (Python Only — Zero LLM)

Computed strictly in `src/contracts/accounting_verifier.py` after Pydantic parsing:

```python
class AccountingCheckStatus(str, Enum):
    VERIFIED = "verified"             # Required total pairs exist AND pass within +/- 0.5% tolerance
    MISMATCH = "mismatch"             # Required total pairs exist AND violate tolerance -> TRIGGERS ROUTER FALLBACK
    NOT_APPLICABLE = "not_applicable" # Partial page / continuation / financial note lacking required pair -> NO FALLBACK


class AccountingCheckResult(BaseModel):
    status: AccountingCheckStatus
    checks_evaluated: list[str] = Field(default_factory=list)
    max_relative_error: float | None = None
    details: str = ""
```

**Verification Rules by `statement_type` (tolerance `ACCOUNTING_TOLERANCE_RATIO = 0.005`):**
1. **`balance_sheet`:**
   - Primary check: `total_assets` vs `total_liabilities_and_equity`.
   - Secondary checks (when all terms exist): `total_current_assets + total_non_current_assets == total_assets`; `total_liabilities + total_equity == total_liabilities_and_equity`.
   - If NO valid check pair is present on the page (e.g., page 2 only shows Liabilities/Equity or continuation table) -> return `NOT_APPLICABLE`.
2. **`income_statement`:**
   - When `net_revenue`, `cogs`, `gross_profit` all exist: check `abs((net_revenue - abs(cogs)) - gross_profit) / max(abs(net_revenue), 1.0) <= 0.005`.
   - Otherwise -> `NOT_APPLICABLE`.
3. **`cash_flow`:**
   - When `beginning_cash`, `net_cash_change`, `ending_cash` exist: check `beginning_cash + net_cash_change == ending_cash` (within tolerance, accounting for small FX effect if present).
   - Otherwise -> `NOT_APPLICABLE`.
4. **`invoice`:**
   - When `invoice_subtotal`, `invoice_tax`, `invoice_total` exist: check `invoice_subtotal + invoice_tax == invoice_total`.
   - Otherwise -> `NOT_APPLICABLE`.
5. **`financial_note` / `other`:** Always `NOT_APPLICABLE`.

---

## 3. vLLM Structured Output & Multimodal Request Contract {#vllm-contract}

- **OpenAI-Compatible Endpoint:** `{VLLM_BASE_URL}/chat/completions` (default vLLM port: `8000`; FastAPI Gateway runs separately on port `8080`).
- **Structured Output Parameter (Preferred OpenAI Standard via Strict Schema Helper):**
  ```python
  # `to_strict_json_schema(FinancialExtraction)` in `src/contracts/financial.py` recursively enforces
  # `additionalProperties: false` and places every property key in `required` (as OpenAI/vLLM `strict: True` demands).
  response_format = {
      "type": "json_schema",
      "json_schema": {
          "name": "financial_extraction",
          "schema": to_strict_json_schema(FinancialExtraction),
          "strict": True,
      },
  }
  ```
  *(Note: Only fall back to legacy `extra_body={"guided_json": ...}` if the pinned vLLM release in `envs/colab/requirements-vllm.txt` lacks `response_format.json_schema` support — document in an ADR if triggered.)*
- **vLLM Server Launch Parity Flags:**
  - `--mm-processor-kwargs '{"min_pixels": 200704, "max_pixels": 1003520}'`
  - `--max-model-len 8192` (increase to `16384` only for multi-page batch runs if VRAM permits)
  - `--gpu-memory-utilization 0.90`

---

## 4. QueryNormalizer & Anti-Collision Ticker Contract (`src/contracts/query_normalizer.py`) {#query-normalizer}

Runs **BEFORE** Redis Semantic Cache lookup and Qdrant filtering so natural-language queries never bypass or corrupt cache pre-filtering.

```python
class NormalizedQuery(BaseModel):
    raw_query: str
    normalized_text: str
    tickers: list[str] = Field(default_factory=list, description="Sorted unique 3-letter VN tickers, e.g. ['HPG', 'VNM']")
    years: list[int] = Field(default_factory=list, description="Sorted unique fiscal years extracted")
    quarters: list[str] = Field(default_factory=list, description="e.g. ['Q4']")
    cache_bypass: bool = Field(
        default=False,
        description="True when len(tickers) != 1 OR len(years) > 1 OR len(quarters) > 1",
    )
    cache_scope_key: str = Field(
        default="UNSCOPED",
        description="Deterministic scope tag, e.g. 'VNM:2024:ocr' or 'BYPASS'",
    )
```

**Mandatory Anti-Collision Rules:**
1. **Longest-Alias-First Matching:** Load `configs/vn_tickers_aliases.json` (e.g., `"vinamilk" -> "VNM"`, `"hòa phát" -> "HPG"`, `"ctcp chứng khoán vndirect" -> "VND"`). Match multi-word company names / aliases BEFORE checking 3-letter ticker codes.
2. **`unit_context_blocklist` (Prevents Currency/Unit False Positives):**
   - Explicitly exclude `VND` (and `VNĐ`) whenever it appears in currency/unit contexts:
     - Preceded by numbers or unit multipliers (`tỷ VND`, `triệu VND`, `nghìn VND`, `đồng`, `đơn vị: VND`, `100 VND`, `theo VND`, `tính bằng VND`).
3. **Ambiguous 3-Letter Ticker Guardlist:**
   - Ambiguous tickers: `AMBIGUOUS_TICKERS = {"VND", "GAS", "CEO", "NET", "POW", "FIT", "NAV", "VIP", "ABS", "IMP", "PET", "SAM", "TCM", "HOT", "APP"}`.
   - Tokens in `AMBIGUOUS_TICKERS` MUST ONLY match when **both**:
     1. NOT matched by `unit_context_blocklist`, AND
     2. Either exact UPPERCASE word boundary (`\bGAS\b`) paired with financial/equity context OR explicitly preceded by a Vietnamese ticker cue (`mã`, `cổ phiếu`, `cp`, `ctcp`, `công ty`, `ticker`).
   - Lowercase occurrences (`"net margin"`, `"gas price"`, `"ceo của..."`) MUST NEVER match.
4. **Multi-Ticker / Multi-Period / Unscoped Cache Safety:**
   - If `len(tickers) != 1` (either 0 tickers or >=2 tickers like *"So sánh VNM và HPG"*) OR `len(years) > 1` OR `len(quarters) > 1`, set `cache_bypass = True` so Semantic Cache NEVER returns a single-company or single-period answer for a cross-company/cross-period/ambiguous query.

---

## 5. Qdrant Collection Contracts {#qdrant-schema}

> **16GB RAM Protection:** BOTH collections MUST set `on_disk_payload=True` so 100K+ chunk text/Markdown payloads do not consume host RAM.

### 5.1 Collection A — Pipeline A (`findoc_ocr_chunks`)
- **Vector:** Single dense vector, `size = 1024` (`BAAI/bge-m3`), `distance = Cosine`.
- **HNSW Config:** `m = 16`, `ef_construct = 128` (baseline benchmarked in Phase 2).
- **Quantization Profiles (Benchmarked in Table 4A):**
  - `none` (FP32)
  - `scalar` (`ScalarType.INT8`, `quantile=0.99`, `always_ram=True`) — **Default Production Profile** (~150 MB RAM for 100K vectors)
  - `binary` (`always_ram=True`, search rescore with `oversampling=3.0`)
- **Payload Storage:** `on_disk_payload = True`
- **Mandatory Payload Fields + Keyword/Integer Indexes:**
  - `doc_id: str` (keyword index)
  - `ticker: str` (keyword index, uppercase 3-letter ticker)
  - `fiscal_year: int` (integer index)
  - `page_num: int` (integer index)
  - `chunk_index: int`
  - `pipeline_type: Literal["ocr"]` (keyword index)
  - `has_table: bool` (bool index)
  - `statement_type: str` (keyword index)
  - `text_markdown: str` (stored on disk; table-aware Markdown keeping column headers & units intact)

### 5.2 Collection B — Pipeline B (`findoc_vision_pages`)
- **Vector:** Multi-vector (`ColPali` / `ColQwen2`), `size = 128`, `distance = Cosine`, `multivector_config = MultiVectorConfig(comparator=MultiVectorComparator.MAX_SIM)`.
- **HNSW Config:** `m = 0` (disabled for 1K–3K page multi-vector late-interaction; paired with `BinaryQuantization(always_ram=True)` SIMD scan + rescore to eliminate multi-vector HNSW build timeouts while keeping exact binary MaxSim recall).
- **Quantization:** `BinaryQuantization(always_ram=True)` (default for Phase 2 & Production to keep 1K–3K pages under ~50 MB RAM; rescore enabled).
- **Payload Storage:** `on_disk_payload = True`
- **Mandatory Payload Fields + Indexes:**
  - `doc_id: str` (keyword index)
  - `ticker: str` (keyword index)
  - `fiscal_year: int` (integer index)
  - `page_num: int` (integer index)
  - `pipeline_type: Literal["vision"]` (keyword index)
  - `image_uri: str` (relative DVC/storage path to 150 DPI PNG)
  - `image_sha256: str`
  - `table_complexity: Literal["simple", "nested_or_scanned", "unknown"]`

### 5.3 Online Query Encoder Parity Contract {#query-encoder-contract}
- **Pipeline A (`ocr`) & Redis Semantic Cache (`1024-dim`):** FastAPI Gateway (`envs/app/`) encodes text queries using **`Xenova/bge-m3` ONNX INT8 (`onnx/model_quantized.onnx`, `569.7 MB`, ~`902 MB` CPU RSS)** (`onnxruntime` CPU, zero PyTorch dependency in `envs/app/`). Phase 2 verified `min_cosine >= 0.975` & `mean_cosine >= 0.980` (`mean=0.9834`, `min=0.9767` vs `BAAI/bge-m3` FP32 — chosen over `model_fp16.onnx` whose CPU upcast spikes to `2,040.6 MB` RSS exceeding `mem_limit: 1536m`; see `ADR/003-bge-m3-onnx-quantization-parity.md`).
- **Pipeline B (`vision`, `128-dim` Multi-Vector):** Because `ColPali` (~3B VLM encoder) cannot fit inside a lightweight CPU Gateway container, online `POST /v1/query` with `pipeline="vision"` delegates query encoding to `COLPALI_ENCODER_URL` (GPU sidecar on Colab/Modal). If `COLPALI_ENCODER_URL` is unset or unreachable, Gateway MUST return explicit `503 Service Unavailable` (NEVER mock vectors).

---

## 6. FastAPI REST & Async Job Contracts {#api-contract}

- **Gateway Port:** `8080` (`http://localhost:8080`), strictly separated from `vLLM` port `8000`.
- **Route Prefixes:** `GET /health` is mounted at root (`/health`) for Docker/Kubernetes probes. All business endpoints are prefixed with `/v1` (`/v1/ingest`, `/v1/jobs/{job_id}`, `/v1/query`).

### 6.1 `GET /health`
Returns `{ "status": "ok", "qdrant": "up|down", "redis": "up|down", "vllm_configured": true|false, "git_commit": "..." }`.

### 6.2 `POST /v1/ingest` (Async Ingestion -> Celery/ARQ)
- **Request Body:**
  ```json
  {
    "doc_id": "VNM_2024_AR",
    "ticker": "VNM",
    "fiscal_year": 2024,
    "file_uri": "data/sample_fixtures/vnm_2024.pdf",
    "pipeline": "ocr"
  }
  ```
  - `pipeline`: `"ocr" | "vision"` (Note: `"vision"` enqueues batch job metadata or invokes configured ColPali GPU endpoint; returns explicit `503` if GPU worker is offline — never mocks).
- **Response (`202 Accepted`):**
  ```json
  {
    "job_id": "uuid-string",
    "status": "queued",
    "pipeline": "ocr"
  }
  ```

### 6.3 `GET /v1/jobs/{job_id}`
- **Response (`200 OK`):**
  ```json
  {
    "job_id": "uuid-string",
    "status": "queued | running | succeeded | failed | dlq",
    "chunks_indexed": 42,
    "error": null,
    "elapsed_ms": 1820.5
  }
  ```

### 6.4 `POST /v1/query`
- **Request Body:**
  ```json
  {
    "query": "Doanh thu thuần và tổng tài sản năm 2024 của Vinamilk là bao nhiêu?",
    "ticker": null,
    "fiscal_year": null,
    "pipeline": "ocr",
    "use_cache": true,
    "top_k": 5,
    "extract_structured": true
  }
  ```
- **Response (`200 OK`):**
  ```json
  {
    "request_id": "uuid-string",
    "answer": "...",
    "extraction": { "...FinancialExtraction or null..." },
    "accounting_check": {
      "status": "verified | mismatch | not_applicable",
      "checks_evaluated": ["total_assets == total_liabilities_and_equity"],
      "max_relative_error": 0.0001,
      "details": ""
    },
    "citations": [
      { "doc_id": "VNM_2024_AR", "ticker": "VNM", "fiscal_year": 2024, "page_num": 12, "score": 0.89 }
    ],
    "routing": {
      "cache_hit": false,
      "cache_bypass": false,
      "model_used": "qwen2.5-vl-7b-awq | gemini-3.5-flash-lite",
      "fallback_triggered": false,
      "fallback_reason": null
    },
    "telemetry": {
      "total_ms": 640.2,
      "retrieval_ms": 28.4,
      "vllm_inference_ms": 512.0,
      "tunnel_rtt_ms": 48.1,
      "cost_usd": 0.00012
    }
  }
  ```

---

## 7. Redis Semantic Cache & Model Router Rules {#cache-router-contract}

### 7.1 Redis Stack Vector Index (`idx:findoc_semantic_cache`)
- **Eviction & Isolation Policy:** Local Redis Stack runs with `--maxmemory 512mb --maxmemory-policy volatile-lru`. Every Semantic Cache hash (`findoc:semcache:*`) is written with explicit `EX 86400` (`TTL=86400s`), whereas Celery broker queues, active job metadata (`findoc:job:*`), and DLQ records (`findoc:dlq`) on DB 1 carry NO TTL so LRU eviction NEVER drops ingestion jobs or DLQ state.
- **Stored Fields:**
  - `ticker` (`TAG`, uppercase 3-letter ticker)
  - `fiscal_year` (`TAG`, stringified e.g. `"2024"` or explicit `"ANY"` — NEVER empty string `""`)
  - `fiscal_quarter` (`TAG`, `"Q1"|"Q2"|"Q3"|"Q4"` or explicit `"ANY"` — NEVER empty string `""`; prevents Q1 vs Q4 cache collision within the same ticker and year)
  - `pipeline` (`TAG`, `"ocr"` or `"vision"`)
  - `extract_structured` (`TAG`, `"true"` or `"false"`)
  - `query_embedding` (`VECTOR FLAT` / `HNSW`, `FLOAT32`, `DIM=1024`, `DISTANCE_METRIC=COSINE`)
  - `response_json` (`TEXT`, serialized response)
  - `model_version` (`TAG`)
- **Mandatory Pre-Filter Query:**
  - ONLY execute lookup when `use_cache == True` AND `normalized_query.cache_bypass == False`.
  - Pre-filter BEFORE vector similarity:
    ```text
    (@ticker:{VNM} @fiscal_year:{2024} @fiscal_quarter:{ANY} @pipeline:{ocr} @extract_structured:{true})=>[KNN 1 @query_embedding $vec AS vector_distance]
    ```
  - **Cache Hit Condition:** `cosine_similarity = 1.0 - vector_distance >= 0.92`.
  - **TTL:** `86400` seconds (24h). Do NOT cache responses where `accounting_check.status == "mismatch"`.

### 7.2 Model Router & Fallback Conditions
1. **Primary Engine:** Fine-tuned `Qwen2.5-VL-7B` served on `vLLM` (`VLLM_BASE_URL`).
2. **Automatic Fallback to Google Gemini API (`gemini-3.5-flash-lite` / `gemini-2.5-pro`)** is triggered ONLY when at least one of the following occurs:
   - `accounting_check.status == "mismatch"` (arithmetic violation > `0.5%` on extracted totals)
   - `FinancialExtraction` Pydantic validation fails after 1 retry
   - `vLLM` HTTP timeout / `5xx` error
   - Retrieval top-1 score is below configured confidence floor (`RETRIEVAL_MIN_SCORE`, default `0.35`) when `pipeline == "ocr"` and image page is available for direct VLM inspection.
3. **NEVER trigger fallback** on `accounting_check.status == "not_applicable"`.

---

## 8. Observability Span Naming (Langfuse Cloud / OpenTelemetry) {#observability-contract}

Every `/v1/query` request creates a root trace named `findoc.query` with `request_id` and these exact child spans:

| Span Name | Mandatory Metadata / Attributes |
| :--- | :--- |
| `query.normalize` | `tickers`, `years`, `cache_bypass`, `latency_ms` |
| `cache.lookup` | `cache_hit`, `similarity_score`, `cache_scope_key`, `latency_ms` |
| `retrieval.qdrant` | `collection`, `pipeline_type`, `top_k`, `top1_score`, `quantization_mode`, `latency_ms` |
| `rerank` | `reranker_model`, `input_count`, `output_count`, `latency_ms` *(if enabled)* |
| `llm.vllm_generate` | `model_version`, `ttft_ms`, `vllm_inference_ms`, `tunnel_rtt_ms`, `prompt_tokens`, `completion_tokens`, `cost_usd` |
| `verify.accounting` | `accounting_status` (`verified`/`mismatch`/`not_applicable`), `max_relative_error`, `checks_evaluated` |
| `fallback.gemini_api` | `fallback_reason`, `gemini_model`, `prompt_tokens`, `completion_tokens`, `cost_usd`, `latency_ms` |
