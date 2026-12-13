# Phase 4: Production LLMOps Gateway, Semantic Cache, Router, Async Queue & Load Test

## 1. Objective
Assemble the end-to-end production serving & ingestion system running safely within the **16 GB local laptop budget**: **FastAPI AI Gateway**, `QueryNormalizer` + **Redis Stack pre-filtered Semantic Cache**, accounting-driven **Model Router + Google Gemini API Fallback**, **Celery/ARQ async ingestion with retries & Dead-Letter Queue (DLQ)**, **Langfuse Cloud** span/cost tracing, and **k6/Locust** 50–100 VU load testing against real Qdrant (100K+ chunks) + Colab Pro vLLM (`cloudflared` tunnel) to populate **Table 4B**.

## 2. Scope Boundary
- **IN SCOPE:**
  - `src/gateway/`: FastAPI app on port **`8080`** (`/health`, `/v1/ingest`, `/v1/jobs/{job_id}`, `/v1/query`), `BGE-M3` ONNX INT8 query encoder (`envs/app/`, zero PyTorch), Redis Stack Semantic Cache (pre-filtered by `ticker`, `fiscal_year`, `pipeline`, `extract_structured`), Model Router + Gemini Fallback, explicit `503` when `pipeline="vision"` and `COLPALI_ENCODER_URL` is offline, Langfuse Cloud tracing with exact span names (`tunnel_rtt_ms` separated from `vllm_inference_ms`), structured JSON logging with `request_id`
  - `src/ingestion/worker.py`: Celery (or ARQ) async ingestion worker running inside `envs/docling/` (`Dockerfile.docling`, `--concurrency=1`, `mem_limit: 2048m`) backed by Redis broker + retry backoff + Dead-Letter Queue (`dlq`)
  - `loadtest/`: `k6` (and/or `Locust`) 50–100 VU scenarios comparing **Semantic Cache OFF vs ON** (including adversarial cross-ticker cache isolation test: VNM vs HPG!)
  - `docker-compose.yml` updated with `--profile core` (`qdrant` `1536m`, `redis-stack` `768m`, `gateway` `1536m` on `:8080`), `--profile ingest` (`celery-worker` `2048m`), `--profile loadtest` (`k6`/`locust` `512m`)
- **OUT OF SCOPE:**
  - DO NOT retrain VLM models or alter DVC splits (Phases 1 & 3)
  - DO NOT write Helm charts, `kind` manifests, Terraform, or GitHub Actions Eval Gate yet (Phase 5)
  - DO NOT spin up self-hosted ClickHouse/Langfuse locally on 16 GB RAM

## 3. Contracts & Dependencies
- Strictly obey `docs/01-contracts.md` (`#query-normalizer`, `#api-contract`, `#cache-router-contract`, `#observability-contract`).
- **Critical Cache Safety Invariants:**
  1. `QueryNormalizer` MUST execute before `cache.lookup`.
  2. Redis Vector Search MUST pre-filter `@ticker`, `@fiscal_year`, `@pipeline`, `@extract_structured` before cosine KNN (`>= 0.92`).
  3. Queries with `cache_bypass=True` (0 tickers, multi-ticker comparisons) MUST skip cache lookup and cache write.
  4. Responses with `accounting_check.status == "mismatch"` MUST NEVER be written to Semantic Cache.
- **Critical Router Fallback Invariant:**
  - Trigger Gemini API fallback on `accounting_check.status == "mismatch"`, schema validation error, or vLLM timeout/5xx.
  - **NEVER** trigger fallback on `accounting_check.status == "not_applicable"`.
- Run `gateway` inside `envs/app/` (`:8080`) and `celery-worker` inside `envs/docling/` (`docker compose --profile core --profile ingest up -d`), pointing `VLLM_BASE_URL` to Colab Pro `cloudflared` tunnel (or Modal endpoint, keeping `:8000` reserved for vLLM).

## 4. Files to Create / Modify
- `src/gateway/__init__.py` (Create)
- `src/gateway/config.py` (Create — Pydantic `BaseSettings` loading `.env`)
- `src/gateway/semantic_cache.py` (Create — Redis Stack `RediSearch` index `idx:findoc_semantic_cache` with mandatory pre-filtering, TTL 24h, cosine `>= 0.92`)
- `src/gateway/router.py` (Create — vLLM primary client + `tunnel_rtt_ms` probe + deterministic `verify_accounting` + Gemini API fallback gated by `--max-budget-usd` / budget cap)
- `src/gateway/tracing.py` (Create — Langfuse Cloud integration enforcing exact span names: `query.normalize`, `cache.lookup`, `retrieval.qdrant`, `rerank`, `llm.vllm_generate`, `verify.accounting`, `fallback.gemini_api`)
- `src/gateway/main.py` (Create — FastAPI routes `/health`, `/v1/ingest`, `/v1/jobs/{job_id}`, `/v1/query`)
- `src/ingestion/worker.py` (Create — Celery/ARQ async ingestion task with exponential backoff retries + DLQ persistence)
- `docker-compose.yml` (Modify — add `gateway`, `celery-worker`, and `k6` services under profiles with `mem_limit`)
- `loadtest/query_load.js` (Create — `k6` script with realistic VN financial queries, repeat/paraphrase distribution for cache hit measurement, and cross-ticker leakage assertions)
- `benchmarks/summarize_loadtest.py` (Create — converts k6 JSON summary + Langfuse stats into **Table 4B** Markdown & provenance-stamped JSON)
- `tests/test_semantic_cache_isolation.py` (Create — integration test proving `"Doanh thu 2024 của VNM?"` NEVER hits cached `"Doanh thu 2024 của HPG?"` even when query cosine similarity > 0.95)
- `tests/test_router_fallback.py` (Create — verifies fallback triggers on `mismatch`, does NOT trigger on `not_applicable`, and handles vLLM 5xx cleanly)
- `tests/test_gateway_api.py` (Create — contract tests for `/health`, `/v1/ingest`, `/v1/jobs/{job_id}`, `/v1/query`, and DLQ transition on poisoned PDF)

## 5. Implementation Steps
1. Implement `semantic_cache.py` against live local Redis Stack and immediately run `tests/test_semantic_cache_isolation.py` (VNM vs HPG isolation + `VND` currency blocklist + `mismatch` non-caching).
2. Implement `router.py` (vLLM OpenAI client + deterministic `verify_accounting` + Gemini fallback + separate `tunnel_rtt_ms` telemetry) and `tracing.py` (Langfuse Cloud spans).
3. Implement `src/ingestion/worker.py` with retry policy (e.g., 3 retries) and explicit DLQ state transition visible via `GET /v1/jobs/{job_id}`.
4. Wire `src/gateway/main.py` and verify all routes with `tests/test_gateway_api.py` and `tests/test_router_fallback.py`.
5. Run local Docker Compose `--profile core --profile ingest` (`docker stats` verifying total RAM `< 5.5 GiB` inside 8 GB WSL2 cap), connect `VLLM_BASE_URL` to Colab Pro L4 `cloudflared` tunnel (from `notebooks/03_colab_vllm_serve_bench.ipynb`), and execute `k6` load tests against `http://localhost:8080` (50 VU: Cache OFF vs Cache ON) to emit `reports/full/phase4_loadtest.md` (**Table 4B**) and verify full trace waterfall in Langfuse Cloud.

## 6. Verification Gate
The Agent MUST run and paste verbatim outputs:
- `pytest tests/test_semantic_cache_isolation.py tests/test_router_fallback.py tests/test_gateway_api.py -v` (100% pass, including VNM vs HPG non-leakage, `not_applicable` non-fallback, and `pipeline="vision"` explicit `503` when `COLPALI_ENCODER_URL` is unset)
- `docker compose --profile core --profile ingest up -d` -> `curl.exe -fsS http://localhost:8080/health` returns `200 OK` and `docker stats --no-stream` shows combined RAM `< 5.5 GiB`
- Async DLQ verification: submit 1 valid sample PDF (`succeeded`) and 1 intentionally corrupted file (`dlq`) to `/v1/ingest` and verify status via `/v1/jobs/{job_id}`
- Smoke load test (`k6 run --vus 5 --duration 30s loadtest/query_load.js`) passes `0` cross-ticker leakage assertions and logs traces to Langfuse Cloud
- Phase 4 Full Sign-off (with Colab L4 tunnel live): `reports/full/phase4_loadtest.md` (**Table 4B**: 50 VU Cache OFF vs Cache ON with `cache_hit_rate`, RPS, p50/p95 E2E latency, `tunnel_rtt_ms`, and Langfuse trace screenshot/link).

## 7. Failure & Escalation Policy
- If Colab `cloudflared` tunnel is offline when running automated unit tests: unit tests (`test_router_fallback.py`, `test_semantic_cache_isolation.py`) may inject controlled HTTP transport test fixtures ONLY inside `tests/` (never inside production `src/` code). NEVER run `benchmarks/summarize_loadtest.py --mode full` or populate Table 4B without a real live vLLM endpoint!
- If Redis Stack image lacks RediSearch module (`FT.CREATE` fails): switch image tag to official `redis/redis-stack-server:<pinned>` and never fall back to naive exact-string dict caching.
