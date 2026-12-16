# 03 — Infrastructure Topology, Hardware Boundaries & Colab Pro Playbook

> **RULE:** Never write code assuming CUDA GPUs exist on the local laptop, and never write Docker commands intended to run inside Google Colab Pro. Respect the exact resource boundaries defined below.

---

## 1. Hardware Inventory & Resource Budget

| Tier | Environment | Exact Hardware / Limits | Allowed Workloads | Prohibited Workloads |
| :--- | :--- | :--- | :--- | :--- |
| **Tier 1: Local Host** | Windows 11/10 + WSL2 + Docker Desktop | `i7-11800H`, **16 GB RAM (15.7 GB usable)**, **RTX 3050 Laptop (4 GB VRAM)**, 477 GB SSD | FastAPI Gateway, Redis Stack, Qdrant (`on_disk_payload=True`), Celery/ARQ worker, Docling/PaddleOCR (small batch), unit/contract tests, k6/Locust load generator, `kind` K8s (when Docker Compose is stopped) | 3B/7B VLM training, vLLM serving, self-hosted Langfuse ClickHouse stack, running Docker Compose + `kind` simultaneously |
| **Tier 2: Batch GPU** | **Google Colab Pro** | T4 (16 GB), **L4 (24 GB)**, A100 (40 GB); ephemeral `/content` SSD; Google Drive persistence | `BGE-M3` 100K batch embedding (T4), `ColPali` 1K–3K page indexing (L4), `Qwen2.5-VL-3B/7B` Unsloth QLoRA SFT+DPO (L4/A100), AWQ/FP8 quant, pure `localhost` vLLM benchmark (L4), temporary `cloudflared` vLLM tunnel for Phase 4 | Docker / Docker Compose, reading/writing thousands of loose PNGs directly on `/content/drive/MyDrive/` |
| **Tier 3: Cloud Free Tier** | SaaS Managed | **Langfuse Cloud** (50K obs/mo), **Local MLflow (`./mlruns`, ADR-004)** + **Git Provenance Reports** + **DVC**, **Hugging Face Hub**, **Google Gemini API** (`gemini-3.5-flash-lite`), **Qdrant Cloud** (1 GB Free), **Redis Cloud** (30 MB Free, RediSearch enabled, single `DB 0`) | Online LLM trace/cost observability, MLflow experiment tracking & model registry (`@Staging -> @Production`), DVC versioning, model hosting, Frontier baseline & fallback, 24/7 Public Live Demo vector DB & semantic cache (300–500 curated pages) | Uncapped paid API loops without `--dry-run` / `--max-budget-usd` / idempotent cache; pushing 100K chunks to 1 GB Free Qdrant; using Upstash Redis (lacks `FT.CREATE` RediSearch module); selecting Redis `DB 1` on Redis Cloud 30 MB Free Tier |
| **Tier 4: Live Demo Hosting (Phase 5)** | **Modal** (Serverless CPU + GPU) + optional **Vercel / HF Spaces** | $30/mo free credit (`max_containers=1`, L4 scale-to-zero `scaledown_window=120`) | 24/7 Public HTTPS Live Demo: Modal CPU FastAPI Gateway (`gateway_app.py` + Swagger `/docs`) + Modal L4 vLLM (`vllm_app.py`) + optional lightweight UI on Vercel/HF Spaces | Idle 24/7 GPU pods; unauthenticated public `/v1/ingest` writes without `DEMO_ADMIN_KEY` |

---

## 2. Local 16 GB RAM Protection Rules (Windows + WSL2)

1. **WSL2 Memory Cap:** Copy `configs/wslconfig.example` to `C:\Users\<Username>\.wslconfig` (`memory=8GB`, `processors=6`, `swap=4GB`) and run `wsl --shutdown`.
2. **Docker Compose Profiles & `mem_limit` Budget:**
   Every service in `docker-compose.yml` MUST carry an explicit `mem_limit` and profile:

   | Service | Profile(s) | `mem_limit` | Notes |
   | :--- | :--- | :---: | :--- |
   | `qdrant` | `core` | `1536m` | Mandatory `on_disk_payload=True`; 100K INT8 vectors use ~150–250 MB RAM |
   | `redis-stack` | `core` | `768m` | RediSearch Semantic Cache + Celery broker (`maxmemory 512mb`, `volatile-lru` so TTL cache keys evict cleanly without touching DB 1 broker/DLQ keys) |
   | `gateway` (`Dockerfile.app`) | `core` | `1536m` | Port `8080:8080`; FastAPI + `BGE-M3` ONNX INT8 query encoder (zero PyTorch) + Router + Langfuse SDK |
   | `celery-worker` (`Dockerfile.docling`) | `ingest` | `2048m` | Async OCR ingestion (`Docling`/`PaddleOCR` + `BGE-M3`) + DLQ (`--concurrency=1`) |
   | `k6` / `locust` | `loadtest` | `512m` | Run only during Phase 4 load benchmarks |

   *Total active `--profile core` footprint: ~2.5–3.5 GB RAM (`core + ingest`: ~4.5–5.5 GB RAM, safe inside 8 GB WSL2 cap).*
3. **Mutually Exclusive Orchestration:**
   - Before starting `kind` Kubernetes cluster in Phase 5, ALWAYS run:
     ```powershell
     docker compose --profile core --profile ingest --profile loadtest down
     ```
4. **No Self-Hosted Langfuse/ClickHouse on 16 GB:**
   - Default `.env` points `LANGFUSE_HOST` to Langfuse Cloud and `MLFLOW_TRACKING_URI` to DagsHub MLflow.
   - An optional `docker-compose.selfhost.yml` MAY exist for 32GB+ machines, never enabled by default.

---

## 3. Google Colab Pro Operating Playbook

### 3.1 GPU Tier Selection & Compute Unit (CU) Conservation

| Job | Recommended Colab GPU | Precision / Dtype | Est. Runtime | Artifact Destination |
| :--- | :--- | :--- | :---: | :--- |
| Batch `BGE-M3` 100K chunks (Phase 2) | **T4 (16 GB)** | `float16` (Turing: NO BF16/FP8) | ~15–25 min | Parquet/Qdrant snapshot -> Google Drive + DagsHub |
| `ColPali` 1K–3K PDF pages (Phase 2) | **L4 (24 GB)** | `bfloat16` | ~10–20 min | Qdrant snapshot + embeddings `.tar` -> Google Drive |
| Baseline & Table 1 Consolidated Eval (`Qwen2.5-VL-3B/7B` Base vs SFT/DPO) (Phase 3 Step 0+6) | **L4 (24 GB)** | `bfloat16` / `AWQ` + `--concurrency 8` | ~15–25 min (all 5 variants on 210 samples) | `reports/full/phase3_table1_extraction.json` -> Git + DagsHub MLflow |
| MVP Training `Qwen2.5-VL-3B` SFT+DPO (Phase 3) | **T4** or **L4** | `float16` (T4) / `bfloat16` (L4) + 4-bit QLoRA | ~30–45 min | LoRA checkpoints -> Drive; metrics -> DagsHub MLflow |
| Flagship `Qwen2.5-VL-7B` SFT+DPO + AWQ/FP8 (Phase 3) | **L4 (24 GB)** (A100 only if merge OOM) | `bfloat16` + 4-bit QLoRA -> AWQ/FP8 | ~1.5–2.5 hr | LoRA -> Drive; Merged + AWQ/FP8 -> **Hugging Face Hub**; Registry -> **DagsHub MLflow** |
| Pure vLLM Benchmark (`concurrency=1,8,32`) (Phase 3) | **L4 (24 GB)** | AWQ / FP8 | ~15 min | `reports/full/phase3_table2_vllm_serving.{json,md}` -> Git |
| Phase 4 E2E vLLM Tunnel (`cloudflared`) | **L4 (24 GB)** | AWQ / FP8 | ~20–30 min | Local Gateway (`:8080`) -> Langfuse Cloud + `reports/full/phase4_loadtest.{json,md}` |

### 3.2 Thin-Notebook & Fast SSD I/O Pattern (Anti-Drive-FUSE Throttling)

Every launcher notebook in `notebooks/` MUST follow this exact lifecycle:
1. Mount Google Drive (`/content/drive`).
2. Clone/pull repo into `/content/work/findoc-vlm` (fast ephemeral local SSD).
3. Install pinned dependencies via `uv pip install --system -r envs/colab/requirements-<task>.txt` (NO Docker).
4. Copy compressed dataset archive (`.tar` / `.parquet`) from `/content/drive/MyDrive/findoc-vlm/data/` (or `dvc pull`) and **extract to `/content/work/data/`** — NEVER iterate loose PNGs directly over Drive FUSE!
5. Run Python CLI with:
   - `--checkpoint-dir /content/drive/MyDrive/findoc-vlm/checkpoints/<run_name>`
   - `--save-steps 50 --resume`
   - `MLFLOW_TRACKING_URI` pointing to DagsHub MLflow.
6. Upon completion, archive compact outputs (`.jsonl`, LoRA adapters ~50–200 MB, reports) to Drive and push merged/quantized model to **Hugging Face Hub**.

### 3.3 Bridging Local Gateway to Colab Pro vLLM (Phase 4)
1. Inside `notebooks/03_colab_vllm_serve_bench.ipynb`, start `vllm serve` on `127.0.0.1:8000` with `--mm-processor-kwargs '{"min_pixels": 200704, "max_pixels": 1003520}'`.
2. **First**, run pure Phase 3 concurrency benchmarks directly against `http://127.0.0.1:8000/v1` (zero internet jitter).
3. **Second** (Phase 4 only), expose the server via Cloudflare Quick Tunnel:
   ```bash
   cloudflared tunnel --url http://127.0.0.1:8000
   ```
4. Set `VLLM_BASE_URL=https://<random>.trycloudflare.com/v1` in local `.env` and run `k6`/`Locust` against local FastAPI Gateway. Measure and log `tunnel_rtt_ms` (via `/health` probe RTT) separately from `vllm_inference_ms` in Langfuse spans and Table 4B.

---

## 4. Phase 5 Cloud & Terraform Scope-Lock (Cost Safety)

1. **Kubernetes Local Validation (`kind`):** Deploy the full CPU stack (`gateway`, `redis-stack`, `qdrant`, `celery-worker`, HPA, readiness/liveness probes) via `helm install` on a local `kind` cluster (after stopping Docker Compose).
2. **Kubernetes GPU Manifest (`vllm-deployment.yaml`):** Include production-ready NVIDIA GPU manifests (`nvidia.com/gpu: "1"`, startup/readiness probes for model warm-up, resource limits) validated in GitHub Actions via `helm lint` and `kubeconform` — do NOT spin up a paid GKE GPU node pool.
3. **Public Live Demo Topology (24/7 Free-Tier Stack — Phase 5):**
   To provide an always-on portfolio `Live demo` URL without keeping the local laptop running:
   - **Vector DB:** **Qdrant Cloud (1 GB Free Tier)** seeded via `scripts/seed_demo_cloud.py` with a curated **300–500 page demo subset** (5–10 VN30 companies, `on_disk_payload=True`, Scalar INT8) — NEVER push the full 100K Corpus B into the 1 GB free cluster.
   - **Semantic Cache:** **Redis Cloud Essentials (30 MB Free Tier with RediSearch module enabled)** — MUST use Redis Cloud (not Upstash Redis, which does not support `FT.CREATE`/`FT.SEARCH` RediSearch vector queries); note that Redis Cloud 30 MB Free Tier exposes **only `DB 0`** (so Modal `gateway_app.py` maps both `REDIS_URL` and `CELERY_BROKER_URL` to `DB 0` with disjoint key prefixes `findoc:semcache:*` vs `findoc:job:*`), `TTL=86400`, and `volatile-lru` / `allkeys-lru`.
   - **Serverless GPU Serving:** `infra/modal/vllm_app.py` serving quantized Hugging Face weights on Modal L4 (`scaledown_window=120`, `max_containers=1`, `--api-key` from `VLLM_API_KEY` secret to block unauthorized direct GPU calls, `--enforce-eager` for faster scale-to-zero cold start, ~$0 idle cost; `VLLM_TIMEOUT_SECONDS=120` in `gateway_app.py` to tolerate 45–90s cold start).
   - **Public HTTPS Gateway & UI:** `infra/modal/gateway_app.py` mounts `src/gateway/main.py` as a lightweight Modal CPU ASGI web endpoint (exposing `/health`, Swagger `/docs`, and `/v1/query`), optionally fronted by a minimal **Vercel (Next.js)** or **Hugging Face Spaces (Gradio/Streamlit)** UI (`demo_ui/`).
   - **Public Demo Abuse & Credit Guardrails (`DEMO_MODE=true`):**
     - Per-IP rate limit (`10 req/min`) on `/v1/query`.
     - Lock `/v1/ingest` behind `X-Demo-Admin-Key` header (or read-only sample selector) so visitors cannot exhaust Qdrant 1 GB / Redis 30 MB quotas.
     - Enforce `max_containers=1` on Modal L4 and daily budget cap on Gemini fallback.
4. **Terraform Scope-Lock (`infra/terraform/`):**
   - **IN SCOPE:** Provisioning low/zero-cost artifact storage (Cloudflare R2 or S3 bucket for DVC/MLflow artifacts + IAM least-privilege policy) and validating IaC cleanly in CI (`terraform fmt -check`, `terraform validate`, `tflint`, `terraform plan` with mock/sandbox backend).
   - **OUT OF SCOPE:** Provisioning live managed Kubernetes GPU clusters (GKE/EKS/AKS).

---

## 5. Required Environment Variables (`.env.example`)

```dotenv
# Core Local Services (Gateway uses :8080 to avoid collision with vLLM :8000)
GATEWAY_PORT=8080
GATEWAY_URL=http://localhost:8080
QDRANT_URL=http://localhost:6333
QDRANT_API_KEY=
REDIS_URL=redis://localhost:6379/0
CELERY_BROKER_URL=redis://localhost:6379/1

# GPU Serving & Optional Vision Query Encoder Sidecar (Colab cloudflared tunnel OR Modal HTTPS endpoint)
VLLM_BASE_URL=http://127.0.0.1:8000/v1
VLLM_API_KEY=not-needed
VLLM_MODEL_NAME=findoc-qwen2.5-vl-7b-awq
VLLM_TIMEOUT_SECONDS=60
COLPALI_ENCODER_URL=

# Public Live Demo Guardrails (Phase 5 Modal Deployment)
DEMO_MODE=false
DEMO_ADMIN_KEY=
DEMO_RATE_LIMIT_RPM=10

# Frontier Baseline & Fallback (Google Gemini API)
GEMINI_API_KEY=
GEMINI_BASELINE_MODEL=gemini-3.5-flash-lite
GEMINI_FALLBACK_MODEL=gemini-3.5-flash-lite
MAX_API_BUDGET_USD=3.0

# Cloud Free Tier Observability & MLOps
LANGFUSE_PUBLIC_KEY=
LANGFUSE_SECRET_KEY=
LANGFUSE_HOST=https://cloud.langfuse.com
MLFLOW_TRACKING_URI=https://dagshub.com/<username>/findoc-vlm.mlflow
MLFLOW_TRACKING_USERNAME=
MLFLOW_TRACKING_PASSWORD=
HF_TOKEN=
```
