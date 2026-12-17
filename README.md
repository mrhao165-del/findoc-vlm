<div align="center">

# FinDoc-VLM

### Multimodal Financial Document Intelligence & LLMOps Platform for Vietnamese Corporate Filings (VN30 / VAS)

[![Live Demo](https://img.shields.io/badge/Live_Demo-Modal_24%2F7-0F4C5C?style=for-the-badge&logo=fastapi&logoColor=white)](https://dghao005--findoc-vlm-gateway-fastapi-app.us-east.modal.run)
[![Hugging Face](https://img.shields.io/badge/Model-Qwen2.5--VL--7B_AWQ-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)](https://huggingface.co/Heikapu/findoc-qwen2.5-vl-7b-sft-dpo-awq)
[![Benchmarks](https://img.shields.io/badge/Benchmarks-5_Verified_Tables-047857?style=for-the-badge)](reports/full/FINAL_BENCHMARK_SUMMARY.md)
[![Tests](https://img.shields.io/badge/Pytest-150_Passed-047857?style=for-the-badge&logo=pytest&logoColor=white)](tests/)

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white)](envs/app/pyproject.toml)
[![FastAPI](https://img.shields.io/badge/FastAPI-Gateway-009688?style=flat-square&logo=fastapi&logoColor=white)](src/gateway/main.py)
[![vLLM](https://img.shields.io/badge/vLLM-XGrammar_JSON-111827?style=flat-square)](infra/modal/vllm_app.py)
[![Qdrant](https://img.shields.io/badge/Qdrant-Scalar_INT8-DC244C?style=flat-square)](src/vectorstore/qdrant_manager.py)
[![Redis Stack](https://img.shields.io/badge/Redis_Cloud-RediSearch_Cache-DC382D?style=flat-square&logo=redis&logoColor=white)](src/gateway/semantic_cache.py)
[![Kubernetes](https://img.shields.io/badge/Kubernetes-Helm_%2B_kind-326CE5?style=flat-square&logo=kubernetes&logoColor=white)](infra/helm/findoc-vlm/)
[![Terraform](https://img.shields.io/badge/Terraform-Scope--Locked_IaC-7B42BC?style=flat-square&logo=terraform&logoColor=white)](infra/terraform/)

<p>
  <a href="#live-demo--published-artifacts">Live Demo</a> ·
  <a href="#product-interface-web-ui-v060">Web UI</a> ·
  <a href="#system-architecture">Architecture</a> ·
  <a href="#verified-production-benchmarks">Benchmarks</a> ·
  <a href="#repository-structure">Repo Map</a> ·
  <a href="#quickstart--operations">Quickstart</a> ·
  <a href="#spec-driven-documentation">Docs & ADRs</a>
</p>

</div>

---

**FinDoc-VLM** is an end-to-end, Spec-Driven AI Engineering platform for querying, structuring, and mathematically verifying **Vietnamese corporate financial statements (VN30 / VAS)** and **scanned invoices**. It unifies all four production AI Engineering pillars—**VLM Post-Training & GPU Serving**, **Multimodal Document AI**, **Production LLMOps**, and **Kubernetes / MLOps CI/CD**—with zero mocked metrics and full artifact provenance.

## Live Demo & Published Artifacts

> **Try the 24/7 Public Live Demo:** [**`https://dghao005--findoc-vlm-gateway-fastapi-app.us-east.modal.run`**](https://dghao005--findoc-vlm-gateway-fastapi-app.us-east.modal.run)
>
> Backed by **300 curated VN30 financial pages (`583` chunks across `34` tickers)** on **Qdrant Cloud (1 GB Free)**, **Redis Cloud RediSearch (30 MB Free)**, and scale-to-zero **Modal NVIDIA L4 GPU (`Heikapu/findoc-qwen2.5-vl-7b-sft-dpo-awq`)** protected by `VLLM_API_KEY` + `DEMO_MODE=true` (`10 RPM`).
> *Note: The first query after 120s of GPU idle wakes the L4 container (~45–90s cold start); warm queries run in ~2–6s, and repeated semantic queries hit Redis Cloud in `<1s` (`290 ms` server latency).*

| Artifact | Link / Verified Status |
| :--- | :--- |
| **24/7 Public Web App & API Gateway** | [`dghao005--findoc-vlm-gateway-fastapi-app.us-east.modal.run`](https://dghao005--findoc-vlm-gateway-fastapi-app.us-east.modal.run) (`Web UI v0.6.0` + `/health` + `/v1/query`) |
| **Flagship Model (`7B SFT + DPO, AWQ`)** | [`Heikapu/findoc-qwen2.5-vl-7b-sft-dpo-awq`](https://huggingface.co/Heikapu/findoc-qwen2.5-vl-7b-sft-dpo-awq) (`Field F1: 0.6771`, `TEDS: 0.9087`) |
| **SFT Ablation Model (`7B SFT, AWQ`)** | [`Heikapu/findoc-qwen2.5-vl-7b-sft-awq`](https://huggingface.co/Heikapu/findoc-qwen2.5-vl-7b-sft-awq) (`Field F1: 0.6678`, `TEDS: 0.9059`) |
| **Edge Variant (`3B SFT + DPO`)** | [`Heikapu/findoc-qwen2.5-vl-3b-sft-dpo`](https://huggingface.co/Heikapu/findoc-qwen2.5-vl-3b-sft-dpo) (`Field F1: 0.6173`, `TEDS: 0.8982`) |
| **Langfuse Cloud E2E Trace Proof** | [7-Span Production Waterfall (`jp.cloud.langfuse.com`)](https://jp.cloud.langfuse.com/project/cmxpn7gx7001dad0ggbxbu81z/traces/a457c5bec9bb27cc86ce76f51bc5c13f) |
| **Programmatic Benchmark Report** | [`reports/full/FINAL_BENCHMARK_SUMMARY.md`](reports/full/FINAL_BENCHMARK_SUMMARY.md) (generated from `mode="full"` JSONs) |

---

## Product Interface (`Web UI v0.6.0`)

A consumer-first, zero-jargon Vietnamese financial Q&A interface mounted natively on the FastAPI Gateway (`/` and `/ui`)—with single-tap VN30 starter queries, deterministic accounting verification badges, tabular VAS financial tables, Excel-safe UTF-8 BOM CSV export, source page citations, contextual follow-up chips, and responsive mobile support (`375px` zero-overflow).

| Desktop Landing (`1440 × 900`) | Mobile Responsive (`375 × 812`) |
| :---: | :---: |
| <img src="docs/assets/ui-desktop-home.png" alt="FinDoc-VLM Web UI v0.6.0 Desktop Home" width="660" /> | <img src="docs/assets/ui-mobile-home.png" alt="FinDoc-VLM Web UI v0.6.0 Mobile Home" width="245" /> |

<p align="center">
  <img src="docs/assets/ui-desktop-result.png" alt="FinDoc-VLM Web UI v0.6.0 Active Result Workspace with Verified Accounting Badge, 4 KPI Tiles, VAS Financial Table, Citations, and Follow-up Chips" width="100%" />
  <br/>
  <em>Active Result Workspace: verified VAS accounting badge, 4-KPI summary row, tabular Vietnamese financial statement table with 1-click Excel CSV download, source report citations, and contextual follow-up chips.</em>
</p>

---

## System Architecture

<p align="center">
  <img src="docs/assets/architecture-overview.jpg" alt="FinDoc-VLM Production Hybrid Architecture Diagram" width="100%" />
</p>

### Core Engineering Pillars

1. **VLM Post-Training & High-Throughput GPU Serving:** Unsloth QLoRA (`SFT + DPO` with assistant-only loss masking and token-length guards) on `Qwen2.5-VL-3B/7B-Instruct`, AWQ W4A16 quantization preserving the BF16 vision tower (`ignore=["lm_head", "re:.*visual.*"]`), strict pixel parity (`IMAGE_DPI=150`, `min_pixels=200704`, `max_pixels=1003520`), and `vLLM` OpenAI-standard JSON Schema constrained decoding (`XGrammar`).
2. **Multimodal Document AI & Retrieval Ablation:** Controlled head-to-head ablation of **Pipeline A** (`Docling` table-aware Markdown + `BGE-M3` ONNX INT8) vs **Pipeline B** (`vidore/colqwen2-v1.0` vision-native multi-vector `MaxSim`), paired with a deterministic 3-state VAS accounting verifier (`verified` / `mismatch` / `not_applicable`).
3. **Production LLMOps, Pre-Filtered Semantic Cache & Scale:** Zero-PyTorch `FastAPI` AI Gateway (`:8080`), deterministic `QueryNormalizer` (VN30 company/alias resolution + currency `VND` unit-context collision guard + multi-ticker cache bypass), `Redis Cloud / Redis Stack` RediSearch TAG pre-filtered Semantic Cache (`ticker`, `fiscal_year`, `fiscal_quarter`, `pipeline`, `extract_structured`, `model_version`), accounting-driven Model Router with SQLite-cached & budget-capped `gemini-3.5-flash-lite` fallback, `Celery` async ingestion + DLQ, `Qdrant` scaled to **103,538 chunks** (`on_disk_payload=True`, Scalar INT8), **Langfuse Cloud v3** 7-span tracing, and `k6` 50-VU load testing.
4. **MLOps, Kubernetes/Helm, Terraform & Automated Eval Gate:** Multi-stage Dockerfiles (`Dockerfile.app`, `Dockerfile.docling`, `Dockerfile.vllm`), 16 GB-safe **Helm chart** verified live on local `kind` Kubernetes + CI-validated NVIDIA GPU manifests (`kubeconform -strict`), **24/7 Free-Tier Cloud Live Demo** (`Modal` CPU Gateway + scale-to-zero `Modal` L4 vLLM + `Qdrant Cloud` + `Redis Cloud`), scope-locked `Terraform` IaC (artifact bucket + least-privilege IAM only), and GitHub Actions **Automated Eval Gate** (`ADR/004`).

<details>
<summary><strong>Interactive Mermaid Diagrams — Request Routing Sequence & 4-Pillar MLOps Pipeline (click to expand)</strong></summary>

#### Online Request Routing & Accounting-Driven Fallback (`sequenceDiagram`)

```mermaid
sequenceDiagram
    autonumber
    actor U as User (Web UI v0.6.0)
    participant GW as FastAPI Gateway<br/>(QueryNormalizer + BGE-M3 ONNX)
    participant RC as Redis Cloud RediSearch<br/>(idx:findoc_semantic_cache)
    participant QD as Qdrant Vector DB<br/>(Scalar INT8 + on_disk)
    participant VL as Modal L4 vLLM<br/>(Qwen2.5-VL-7B AWQ + XGrammar)
    participant AV as Python VAS Verifier
    participant GM as Gemini 3.5 Flash-Lite<br/>(SQLite Cache + Budget Cap)
    participant LF as Langfuse Cloud v3

    U->>GW: POST /v1/query (Vietnamese financial question)
    GW->>GW: Normalize ticker (VN30 aliases + VND currency guard),<br/>fiscal year/quarter, multi-ticker bypass check
    alt Single-ticker & cache enabled
        GW->>RC: Pre-filtered KNN (@ticker @year @quarter @pipeline)
        alt Similarity >= 0.92 (Cache Hit)
            RC-->>GW: Cached QueryResponse (0 cross-ticker leakage)
            GW-->>LF: Flush 7-span trace (cache_hit=true, cost=$0.00)
            GW-->>U: 200 OK (48.4ms local / 290ms cloud server)
        end
    end
    GW->>QD: Scalar INT8 search (strict ticker filter, top_k=4)
    QD-->>GW: Top-K VN30 table chunks + page citations
    GW->>VL: OpenAI Chat Completions + XGrammar JSON Schema (Bearer VLLM_API_KEY)
    VL-->>GW: Structured FinancialExtraction JSON
    GW->>AV: Deterministic VAS Accounting Check (±0.5% tolerance)
    alt status == mismatch OR schema/upstream error
        GW->>GM: Guarded fallback extraction
        GM-->>GW: Verified fallback extraction
    end
    opt Single-ticker & status != mismatch
        GW->>RC: Store response + float32 embedding (TTL 24h)
    end
    GW-->>LF: Flush 7-span trace (latency, tokens, cost_usd)
    GW-->>U: 200 OK (Answer + KPIs + VAS Table + Citations)
```

#### Offline Training, Retrieval Ablation & CI/CD Promotion Flow (`flowchart TD`)

```mermaid
flowchart TD
    subgraph DATA["1. Curated Dual-Corpus & DVC"]
        CA["Corpus A: VietFinTab + ViFinTab + CORD-v2 + VN30 PDFs<br/>Group-Split by (doc_id / ticker) — Zero Leakage"]
        CB["Corpus B: 100,000 Chunks (702 Reports, 56 Tickers)<br/>Scale & Quantization Stress Corpus"]
    end

    subgraph RET["2. Multimodal Retrieval Ablation"]
        PA["Pipeline A: Docling Table-Aware Markdown + BGE-M3 ONNX INT8"]
        PB["Pipeline B: vidore/colqwen2-v1.0 Multi-Vector MaxSim"]
    end

    subgraph TRAIN["3. VLM Post-Training (Colab Pro L4)"]
        SFT["Unsloth QLoRA SFT<br/>Assistant-Only Loss Masking"]
        DPO["Hard-Negative DPO Alignment<br/>JSON + Numeric Fidelity"]
        AWQ["AWQ W4A16 Quantization<br/>BF16 Vision Tower Preserved"]
        HF["Hugging Face Hub<br/>Heikapu/findoc-qwen2.5-vl-7b-sft-dpo-awq"]
        SFT --> DPO --> AWQ --> HF
    end

    subgraph GATE["4. Automated Eval Gate & Deployment"]
        EG["CI/CD Eval Gate (ADR/004)<br/>Field F1, TEDS, Raw JSON %, Zero Regressions"]
        K8S["Helm Chart + kind CPU Verification<br/>kubeconform -strict (CPU & GPU Manifests)"]
        TF["Scope-Locked Terraform<br/>Artifact Bucket + Least-Privilege IAM"]
        MOD["24/7 Cloud Live Demo<br/>Modal L4 + Modal Gateway + Qdrant/Redis Cloud"]
        EG --> K8S
        EG --> TF
        EG --> MOD
    end

    CA --> PA
    CA --> PB
    CA --> SFT
    CB --> PA
    HF --> EG
    PA --> EG
    PB --> EG
```

</details>

---

## Verified Production Benchmarks

<p align="center">
  <img src="docs/assets/benchmark-highlights.jpg" alt="FinDoc-VLM Verified Production Benchmark Highlights" width="100%" />
</p>

> **Audit Guarantee:** Every number below is generated programmatically from real `mode="full"` benchmark artifacts in [`reports/full/`](reports/full/) (`FINAL_BENCHMARK_SUMMARY.md`). Zero synthetic or mocked results.

### Table 1: Fine-Tuning vs Prompting / Frontier API (`210` Held-out Pages, `NVIDIA-L4-22GB`)

| Model Variant | Unconstrained JSON Val. (%) | Field F1 (Constrained) | Table TEDS Full (Struct) | Accounting Verified (%) | Cost / 1K Pages ($) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Base `Qwen2.5-VL-3B-Instruct` | 0.0% | 0.1309 | 0.4628 (0.7510) | 30.8% (4/13) | $0.7815 |
| Fine-tuned `Qwen2.5-VL-3B` (`SFT + DPO`) | 95.7% | 0.6173 | 0.8982 (0.9214) | 53.8% (7/13) | $1.3452 |
| Base `Qwen2.5-VL-7B-Instruct` | 0.0% | 0.1408 | 0.4885 (0.8014) | 76.9% (10/13) | $1.7825 |
| Fine-tuned `Qwen2.5-VL-7B` (`SFT only, AWQ`) | 96.7% | 0.6678 | 0.9059 (0.9265) | 46.2% (6/13) | $1.2384 |
| **Fine-tuned `Qwen2.5-VL-7B` (`SFT + DPO, AWQ`) (Flagship)** | **96.7%** | **0.6771** | **0.9087 (0.9276)** | 46.2% (6/13) | $1.2401 |
| Frontier API (`gemini-3.5-flash-lite`) | 99.0% | 0.4480 | 0.7745 (0.8267) | 100.0% (13/13) | $0.8784 |

### Table 2: Pure Localhost vLLM Serving (`Heikapu/findoc-qwen2.5-vl-7b-sft-dpo-awq`, `AWQ_W4A16_ASYM`, `NVIDIA-L4-22GB`)

| Concurrency | Requests OK / Failed | TTFT p50 / p95 (ms) | TPOT (ms/tok) | Throughput (tok/s) | Peak VRAM (GiB) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 32 / 0 | 819.41 / 869.97 | 19.42 | 49.75 | 19.81 |
| 8 | 32 / 0 | 122.52 / 534.01 | 22.81 | 303.52 | 19.81 |
| **32** | **32 / 0** | **890.56 / 1169.44** | **32.30** | **663.22 (`13.3×`)** | **19.81** |

### Table 3: Multimodal Retrieval Ablation (`2,545` VN30 Pages, `160` Held-out Queries)

| Pipeline | Recall@5 (Simple / Nested / Overall) | MRR@10 | Avg / p95 Latency (ms) | Index RAM (MB) | Peak GPU VRAM (GiB) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Pipeline A** (`Docling` OCR + `BGE-M3`) | 0.2250 / 0.2000 / 0.2125 | 0.1348 | 6.97 / 7.83 | 198.59 | 2.44 |
| **Pipeline B** (`vidore/colqwen2-v1.0` MaxSim) | **0.4750 / 0.3625 / 0.4188** | **0.3260** | 603.96 / 818.50 | 633.79 | 4.55 |

### Table 4A: Qdrant 100K Scale & Quantization (`500` Queries vs Brute-Force Exact)

| Quantization Profile | Recall@10 vs Exact | Qdrant RAM (MB) | Search Latency p50 / p95 (ms) | Index Build (s) |
| :--- | :---: | :---: | :---: | :---: |
| Full FP32 (`on_disk=False`) | 0.9970 | 112.7 | 16.21 / 26.73 | 119.05 |
| **Scalar INT8 (`on_disk=True`, `always_ram=True`)** | **0.9868** | **215.7** | **18.77 / 30.95** | **112.52** |
| Binary (`on_disk=True`, `always_ram=True`, `rescore=True`) | 0.7490 | 130.9 | 18.06 / 32.83 | 105.52 |

### Table 4B: End-to-End LLMOps Gateway Load Test (`50` VUs, `103,538` Indexed Chunks, `k6`)

| Scenario | Requests (Fail Rate) | Cache Hit (%) | RPS | E2E p50 / p95 (ms) | Tunnel RTT p50 (ms) | Cross-Ticker Leakage | Amortized Cost Reduction |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Cache OFF** (`50` VUs) | 572 (0.00%) | 0.00% | 5.71 | 4089.89 / 36773.89 | 203.98 | 0 | Baseline |
| **Cache ON** (`50` VUs, `>=0.92`, pre-filtered) | 1242 (0.00%) | **83.74%** | **11.78 (`2.06×`)** | **48.43 (`84.4×` faster)** / 30570.74 | 181.50 | **0** | **48.64%** |

### Key Engineering Takeaways

- **Domain Fine-Tuned 7B VLM Outperforms Frontier API:** `Qwen2.5-VL-7B (SFT + DPO, AWQ)` improves Field F1 by **+53.6 pts** over Base 7B (`0.1408 → 0.6771`) and beats `gemini-3.5-flash-lite` by **+22.9 pts** on Field F1 (`0.6771 vs 0.4480`) and **+13.4 pts** on Table TEDS (`0.9087 vs 0.7745`), while raising raw unconstrained JSON validity from **`0.0%` to `96.7%`**.
- **Linear Continuous Batching on Single L4 GPU:** vLLM AWQ W4A16 scales **`13.3×`** (`49.75 → 663.22 tok/s`) from `c=1` to `c=32` with `0` failed requests at a constant `19.81 GiB` VRAM.
- **Vision-Native vs OCR Retrieval Trade-off:** `ColQwen2` nearly doubles Recall@5 (`0.4188 vs 0.2125`) and boosts MRR@10 `2.4×` (`0.3260 vs 0.1348`) on complex nested Vietnamese tables, while OCR + `BGE-M3` Scalar INT8 scales to `100K+` chunks in `215.7 MB` RAM at `18.77 ms` p50 latency (`0.9868` Recall@10 vs exact).
- **Zero-Leakage Pre-Filtered Semantic Cache:** Under `50` concurrent VUs, metadata-scoped RediSearch caching achieves **`83.74%`** hit rate, cuts median latency **`84.4×`** (`4,089.9 ms → 48.4 ms`), cuts amortized serving cost **`48.64%`**, and achieves **`0` cross-ticker leakages** across `1,814` total requests.

---

## Repository Structure

```text
findoc-vlm/
├── AGENTS.md                       # Non-negotiable engineering rules, anti-mocking & cost guardrails
├── docker-compose.yml              # 16 GB RAM-safe local stack (core + ingest profiles)
├── configs/
│   └── eval_gate_thresholds.yaml   # Hard CI/CD promotion gate thresholds for flagship model
├── docker/                         # Production multi-stage Dockerfiles (app, docling, vllm)
├── src/
│   ├── contracts/                  # Single Source of Truth: Pydantic schemas, QueryNormalizer, VAS Verifier
│   ├── data/                       # Dual-corpus prep, anti-leakage group split, VLM image resizing
│   ├── ingestion/                  # Docling OCR pipeline, ColQwen2 vision pipeline, Celery worker + DLQ
│   ├── vectorstore/                # Qdrant manager (Scalar/Binary/Multi-vector) & BGE-M3 ONNX INT8
│   ├── training/                   # Unsloth QLoRA SFT + hard-negative DPO + vision-safe AWQ/FP8 export
│   ├── eval/                       # TEDS / Field F1 harness & Automated MLflow/Report Eval Gate
│   └── gateway/                    # FastAPI Gateway, RediSearch Semantic Cache, Router, Langfuse, Web UI v0.6.0
├── benchmarks/                     # Reproducible full-mode benchmarks (Tables 1, 2, 3, 4A)
├── loadtest/                       # k6 50-VU load test script (Table 4B, Cache OFF vs ON)
├── notebooks/                      # Thin Colab Pro notebooks (baseline, ColQwen2, SFT+DPO, vLLM bench)
├── infra/
│   ├── helm/findoc-vlm/            # Production Helm chart (values.yaml CPU + values-gpu.yaml NVIDIA)
│   ├── k8s/verify_kind.ps1         # Automated local kind cluster end-to-end verification
│   ├── modal/                      # 24/7 Cloud Live Demo (vllm_app.py L4 + gateway_app.py CPU ASGI)
│   └── terraform/                  # Scope-locked IaC (artifact bucket + least-privilege IAM only)
├── reports/full/                   # Verified full-mode JSON reports & FINAL_BENCHMARK_SUMMARY.md
├── docs/                           # Spec-driven architecture, contracts, phase specs & visual assets
├── ADR/                            # Architecture Decision Records (ADR-001 through ADR-004)
└── tests/                          # 150 unit & contract tests (ruff + mypy --strict + pytest)
```

---

## Quickstart & Operations

### 1. Local Docker Compose Stack (16 GB RAM Safe)

```powershell
cp .env.example .env
docker compose --profile core up -d --build
curl.exe -fsS http://127.0.0.1:8080/health
# Open Web UI v0.6.0 at http://127.0.0.1:8080/
```

### 2. Local `kind` Kubernetes + Helm Verification *(Stop Docker Compose First!)*

```powershell
docker compose --profile core down
.\infra\k8s\verify_kind.ps1
```

Validates the CPU Helm chart (`gateway` + HPA + probes, `celery-worker`, `qdrant` with `on_disk_payload=true`, `redis-stack` with `volatile-lru`) live on `kind` and tears down automatically. Production NVIDIA GPU manifests (`infra/helm/findoc-vlm/values-gpu.yaml`) are validated in CI via `helm lint` + `kubeconform -strict`.

### 3. Automated CI/CD Eval Gate (`ADR/004`)

```powershell
# Sync verified reports/full/*.json into local ./mlruns (@Staging) and validate promotion gate
.venv\Scripts\python.exe -m src.eval.mlflow_gate --sync-from-reports --source mlflow --dry-run

# Deterministic CI report gate (executed in .github/workflows/infra-and-eval-gate.yml)
.venv\Scripts\python.exe -m src.eval.mlflow_gate --source reports --thresholds configs/eval_gate_thresholds.yaml --dry-run
```

### 4. Deploy Your Own 24/7 Free-Tier Cloud Live Demo (Modal + Qdrant Cloud + Redis Cloud)

```powershell
# 1. Seed 300 curated VN30 pages to Qdrant Cloud (1 GB Free) & verify Redis Cloud RediSearch (30 MB Free)
.venv\Scripts\python.exe -m scripts.seed_demo_cloud --limit 300 --recreate

# 2. Create Modal Secret `findoc-demo-secrets` and deploy protected L4 vLLM + CPU Gateway UI
modal deploy infra/modal/vllm_app.py
modal deploy infra/modal/gateway_app.py
```

### 5. Local Static & Test Gate

```powershell
.venv\Scripts\ruff.exe check --config envs/app/pyproject.toml src tests benchmarks scripts infra/modal demo_ui
.venv\Scripts\mypy.exe --config-file envs/app/pyproject.toml src/contracts src/eval src/data src/vectorstore src/ingestion src/training src/gateway benchmarks scripts
.venv\Scripts\pytest.exe tests/ -q
```

---

## Spec-Driven Documentation

| Document | Purpose |
| :--- | :--- |
| [`AGENTS.md`](AGENTS.md) | Hard rules, anti-mocking policy, Colab Pro Thin-Notebook rules, cost guardrails |
| [`docs/00-master-architecture.md`](docs/00-master-architecture.md) | End-to-end architecture, dependency isolation matrix, complete CV Benchmark Matrix |
| [`docs/01-contracts.md`](docs/01-contracts.md) | **Single Source of Truth:** Pydantic schemas, accounting verifier, `QueryNormalizer`, Qdrant, FastAPI, Redis, vLLM, Langfuse spans |
| [`docs/02-data-and-eval-spec.md`](docs/02-data-and-eval-spec.md) | Dual-corpus split, anti-leakage group split, TEDS / Field F1 / Recall@10 formulas |
| [`docs/03-infra-topology.md`](docs/03-infra-topology.md) | Hybrid hardware boundary: Local 16 GB laptop vs Colab Pro vs Cloud Free Tier vs Modal |
| [`docs/phases/`](docs/phases/) | 6 vertical-slice phase execution specs (`phase-0` through `phase-5`) |
| [`ADR/`](ADR/) | Architecture Decision Records ([`ADR-001`](ADR/001-hybrid-colab-cloud-free-tier.md) · [`ADR-002`](ADR/002-dataset-selection.md) · [`ADR-003`](ADR/003-bge-m3-onnx-quantization-parity.md) · [`ADR-004`](ADR/004-mlflow-local-and-report-eval-gate.md)) |
