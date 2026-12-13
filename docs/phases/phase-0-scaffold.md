# Phase 0: Foundation, Contracts Package & 16GB-Safe Local Stack

## 1. Objective
Scaffold the isolated multi-environment repository structure, implement the shared `src/contracts/` Single-Source-of-Truth package (Pydantic schemas, constants, 3-state deterministic `accounting_check`, `QueryNormalizer` with anti-collision blocklist), stand up the 16GB-safe local Docker Compose core stack (`Qdrant` + `Redis Stack`), and enable Phase 0 CI lint/typecheck/unit tests.

## 2. Scope Boundary
- **IN SCOPE:**
  - Isolated environment files (`envs/app/`, `envs/docling/`, `envs/colab/requirements-*.txt`)
  - `.env.example`, `docker-compose.yml` (profiled: `core`, `ingest`, `loadtest`, with `mem_limit`), optional `docker-compose.selfhost.yml`
  - `src/contracts/`: constants (`IMAGE_DPI`, `VLM_MIN_PIXELS`, `VLM_MAX_PIXELS`), `FinancialExtraction`, deterministic `accounting_verifier` (3-state enum), `QueryNormalizer` (`unit_context_blocklist` + `AMBIGUOUS_TICKERS`), provenance helper, and idempotent paid-API cache utility (`sha256(model + prompt + image_hash + schema_hash)`)
  - Minimal `configs/vn_tickers_aliases.json` seed dictionary
  - Contract unit test suite (`tests/test_contracts.py`, `tests/test_accounting_verifier.py`, `tests/test_query_normalizer.py`, `tests/test_api_cache.py`)
  - `.github/workflows/ci.yml` (Ruff, mypy, pytest on `envs/app`)
- **OUT OF SCOPE:**
  - DO NOT download Hugging Face datasets or run DVC pipelines yet (Phase 1)
  - DO NOT write Docling, ColPali, or Qdrant ingestion pipelines (Phase 2)
  - DO NOT write Unsloth training scripts or vLLM serving scripts (Phase 3)
  - DO NOT implement FastAPI `/v1/query` RAG logic or Celery workers (Phase 4)
  - DO NOT write Helm charts or Terraform (Phase 5)

## 3. Contracts & Dependencies
- Strictly implement every schema, enum, and rule in `docs/01-contracts.md` (`#constants`, `#financial-schema`, `#query-normalizer`, `#api-contract`).
- Respect 16GB RAM budget in `docs/03-infra-topology.md`: default telemetry targets **Langfuse Cloud** and **DagsHub MLflow**; do NOT run ClickHouse/Langfuse self-hosted containers in `--profile core`.
- All local dev commands run inside `envs/app/` (Python 3.11).

## 4. Files to Create / Modify
- `.env.example` (Create)
- `docker-compose.yml` (Create — profiles: `core`, `ingest`, `loadtest`; explicit `mem_limit`)
- `envs/app/pyproject.toml` (Create)
- `envs/docling/pyproject.toml` (Create)
- `envs/colab/requirements-colpali.txt` (Create)
- `envs/colab/requirements-unsloth.txt` (Create)
- `envs/colab/requirements-vllm.txt` (Create)
- `configs/vn_tickers_aliases.json` (Create — curated top VN tickers + company aliases including ambiguous tickers `VND`, `GAS`, `CEO`, `NET`, `POW`, `FIT`)
- `src/contracts/__init__.py` (Create)
- `src/contracts/constants.py` (Create)
- `src/contracts/financial.py` (Create — `FinancialLineItem`, `ReportedTotals`, `FinancialExtraction` with `primary_period_label`, `ConfigDict(extra="forbid")`, and `to_strict_json_schema()`)
- `src/contracts/accounting_verifier.py` (Create)
- `src/contracts/query_normalizer.py` (Create)
- `src/contracts/api.py` (Create)
- `src/contracts/provenance.py` (Create)
- `src/contracts/api_cache.py` (Create — SQLite/JSONL idempotent response cache + `--dry-run`/`--max-budget-usd` budget guard)
- `tests/test_contracts.py` (Create — verifies Pydantic validation, `ConfigDict(extra="forbid")`, and that `to_strict_json_schema(FinancialExtraction)` contains zero free-form `additionalProperties: true` and lists every property in `required` for vLLM `strict: True` & Gemini `response_schema` compatibility)
- `tests/test_accounting_verifier.py` (Create — test `verified`, `mismatch`, `not_applicable` across all `StatementType`s + partial pages)
- `tests/test_query_normalizer.py` (Create — explicitly test `"Doanh thu của Vinamilk tính theo tỷ VND là bao nhiêu?"` -> `tickers=["VNM"]`, NOT `["VNM", "VND"]`; test lowercase `"net margin"`, `"gas price"` -> no match; test `"So sánh VNM và HPG 2024"` -> `cache_bypass=True`)
- `tests/test_api_cache.py` (Create — verify cache hit on identical key, cache miss when `schema_hash` changes, and budget cap enforcement)
- `.github/workflows/ci.yml` (Create)

## 5. Implementation Steps
1. Create isolated dependency definitions (`envs/app/`, `envs/docling/`, `envs/colab/requirements-*.txt`) with explicit pinned/bounded versions.
2. Implement `src/contracts/constants.py` locking `IMAGE_DPI = 150`, `VLM_MIN_PIXELS = 200_704`, `VLM_MAX_PIXELS = 1_003_520`, `ACCOUNTING_TOLERANCE_RATIO = 0.005`, `SEMANTIC_CACHE_THRESHOLD = 0.92`.
3. Implement `FinancialExtraction`, `ReportedTotals` (anchored to `primary_period_label`), and `to_strict_json_schema()` in `src/contracts/financial.py`, plus deterministic 3-state `verify_accounting(extraction)` in `src/contracts/accounting_verifier.py`.
4. Implement `QueryNormalizer` in `src/contracts/query_normalizer.py` backed by `configs/vn_tickers_aliases.json`, `unit_context_blocklist`, longest-alias-first matching, `AMBIGUOUS_TICKERS` uppercase/cue guard, and `cache_bypass` rules.
5. Implement `src/contracts/provenance.py` and `src/contracts/api_cache.py` (keyed by `sha256(model + prompt + image_hash + schema_hash)` with `BudgetExceededError` guard).
6. Author `docker-compose.yml` with `--profile core` (`qdrant` `1536m`, `redis-stack` `768m`), healthchecks, and `.env.example`.
7. Write comprehensive unit tests covering every edge case and configure GitHub Actions CI.

## 6. Verification Gate
The Agent MUST run all commands below on local Windows/PowerShell and paste verbatim outputs:
- `ruff check src tests` (0 errors)
- `mypy src/contracts` (0 errors)
- `pytest tests/test_contracts.py tests/test_accounting_verifier.py tests/test_query_normalizer.py tests/test_api_cache.py -v` (100% pass, including `VND` currency blocklist, ambiguous ticker lowercase guard, partial-page `not_applicable`, and `schema_hash` cache invalidation tests)
- `docker compose --profile core up -d` followed by health checks confirming Qdrant (`http://localhost:6333/readyz`) and Redis Stack (`redis-cli PING` + `FT._LIST`) respond cleanly, and `docker stats --no-stream` shows combined container RAM `< 1.5 GiB`.
- Clean shutdown check: `docker compose --profile core down`.

## 7. Failure & Escalation Policy
- If Docker Desktop / WSL2 is not running on the local host: do NOT fake `docker compose` output; stop, report the exact daemon error, and ask the user to start Docker Desktop (and apply `configs/wslconfig.example` if not yet set).
- If any dependency conflict arises in `envs/app/pyproject.toml`, resolve cleanly within `envs/app/` without touching `envs/docling/` or `envs/colab/`.
