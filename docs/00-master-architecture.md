# 00 — Master Architecture & Benchmark Matrix

## 1. System Overview

**FinDoc-VLM** is an end-to-end multimodal document intelligence and LLMOps platform built for **Vietnamese corporate financial statements (Balance Sheet, Income Statement, Cash Flow, Notes) and scanned invoices**.

It integrates four production AI Engineering pillars into one coherent architecture:
1. **Pillar 1 — VLM Post-Training & GPU Serving:** Unsloth QLoRA (`SFT + DPO`) on `Qwen2.5-VL-3B` (MVP) and `Qwen2.5-VL-7B` (flagship), AWQ/FP8 quantization, `vLLM` serving with constrained JSON Schema decoding (`XGrammar`/`Outlines`), and high-concurrency latency/throughput benchmarking.
2. **Pillar 2 — Multimodal Document AI & Ablation:** Fair comparison between **Pipeline A** (`Docling`/`PaddleOCR` table-aware Markdown + `BGE-M3`) and **Pipeline B** (`ColPali`/`ColQwen2` multi-vector visual retrieval + `MaxSim`) backed by deterministic accounting verification.
3. **Pillar 3 — Production LLMOps, Caching, Routing & Scale:** `FastAPI` AI Gateway, deterministic `QueryNormalizer` + `Redis Stack` pre-filtered Semantic Cache, accounting-driven Model Router with **Google Gemini API** fallback, `Celery/ARQ` async ingestion with DLQ, `Qdrant` at **100K–150K+ chunks**, **Langfuse Cloud** span tracing, and `k6`/`Locust` load testing.
4. **Pillar 4 — MLOps & Cloud Infrastructure:** `DVC` anti-leakage data versioning, **DagsHub MLflow** tracking & model registry, `Kubernetes`/`Helm` (`kind` local CPU verification + GPU serving manifests), scope-locked `Terraform` IaC, and GitHub Actions automated Eval Gate.

---

## 2. End-to-End Architecture Diagram

```mermaid
flowchart TD
    Client["Client / k6 Load Test / Web UI"] --> GW["FastAPI AI Gateway (Local CPU / K8s)"]

    subgraph OnlinePath["Online Query & Extraction Path"]
        GW --> QN["QueryNormalizer (Alias + Ambiguous Ticker + Blocklist)"]
        QN --> Cache{"Redis Stack Semantic Cache<br/>(Pre-filter: ticker, year, pipeline<br/>Cosine >= 0.92)"}
        Cache -- "Hit" --> Resp["JSON Response + Provenance"]
        Cache -- "Miss / Bypass" --> Router["Model & Pipeline Router"]

        Router -- "pipeline=ocr" --> QdrantA["Qdrant: findoc_ocr_chunks<br/>(100K+ BGE-M3, Scalar INT8, on_disk_payload)"]
        Router -- "pipeline=vision" --> QdrantB["Qdrant: findoc_vision_pages<br/>(ColPali MultiVector MaxSim + Binary Quant)"]

        QdrantA --> VLLM["vLLM GPU Server (Colab L4 / Modal L4)<br/>Fine-tuned Qwen2.5-VL-7B AWQ/FP8<br/>response_format: json_schema"]
        QdrantB --> VLLM

        VLLM --> Verify["Deterministic Python Verifier<br/>accounting_check: verified | mismatch | not_applicable"]
        Verify -- "verified / not_applicable" --> StoreCache["Write Redis Semantic Cache"] --> Resp
        Verify -- "mismatch OR schema/runtime error" --> Gemini["Fallback: Google Gemini API<br/>(gemini-3.5-flash-lite / pro)"] --> Resp
    end

    subgraph AsyncIngestion["Async Ingestion Path"]
        GW -- "POST /v1/ingest" --> Queue["Redis Queue + DLQ"]
        Queue --> Worker["Celery / ARQ Worker"]
        Worker -- "Pipeline A" --> Docling["Docling / PaddleOCR<br/>Table-Aware Chunking + BGE-M3"] --> QdrantA
        Worker -- "Pipeline B (Batch GPU)" --> ColPali["ColPali / ColQwen2 (Colab Pro L4)<br/>IMAGE_DPI=150"] --> QdrantB
    end

    subgraph OfflineMLOps["Offline Training, Eval & MLOps"]
        DVC["DVC (DagsHub Remote)<br/>Group-Split Datasets"] --> Train["Colab Pro L4/A100<br/>Unsloth QLoRA SFT + DPO"]
        Train --> MLflow["DagsHub MLflow<br/>Experiments + Model Registry"]
        Train --> HF["Hugging Face Hub<br/>Merged + AWQ/FP8 Weights"]
        MLflow --> CIGate["GitHub Actions Eval Gate<br/>Promote Staging -> Production"]
        HF --> VLLM
    end

    GW -. "Async Spans" .-> Langfuse["Langfuse Cloud (Free Tier)<br/>cost_usd, ttft_ms, tunnel_rtt_ms, cache_hit"]
```

---

## 3. Dependency & Environment Isolation Matrix

`FinDoc-VLM` combines libraries with severe `torch` / `transformers` / `flash-attn` / CUDA conflicts (`unsloth`, `vllm`, `colpali-engine`, `docling`/`paddleocr`). **NEVER merge these into a single environment.**

| Service / Workload | Environment Spec | Target Hardware | Core Dependencies | Responsibility |
| :--- | :--- | :--- | :--- | :--- |
| **gateway, eval** | `envs/app/pyproject.toml` (`docker/Dockerfile.app`, Python 3.11) | Local CPU (16GB RAM) / `kind` K8s | `fastapi`, `uvicorn`, `pydantic>=2`, `onnxruntime` + `tokenizers` (`BGE-M3` INT8 query encoder, zero PyTorch), `qdrant-client`, `redis`, `langfuse`, `mlflow`, `google-genai`, `apted`, `pytest`, `ruff`, `mypy` | AI Gateway (`:8080`), `QueryNormalizer`, Semantic Cache, Router, Deterministic Verifier, Eval harness |
| **ingestion-ocr & celery-worker** | `envs/docling/pyproject.toml` (`docker/Dockerfile.docling`, Python 3.11) | Local CPU or RTX 3050 (4GB) / `kind` K8s | `celery`/`arq`, `redis`, `qdrant-client`, `docling` (or `paddleocr`), `pypdfium2`, `FlagEmbedding`/`onnxruntime` (`BGE-M3`) | Async `celery-worker` + Pipeline A: PDF -> layout/table-aware Markdown -> `BGE-M3` embeddings + DLQ |
| **ingestion-vision** | `envs/colab/requirements-colpali.txt` | Google Colab Pro **L4 (24GB)** | `colpali-engine`, `torch`, `transformers`, `pdf2image`/`pypdfium2`, `qdrant-client` | Pipeline B: PDF -> PNG (`150 DPI`) -> ColPali multi-vector embeddings -> Qdrant snapshot/upsert |
| **training** | `envs/colab/requirements-unsloth.txt` | Google Colab Pro **L4 (24GB)** / **A100 (40GB)** | `unsloth`, `trl`, `peft`, `bitsandbytes`, `datasets`, `mlflow`, `autoawq`/`llmcompressor` | `Qwen2.5-VL-3B/7B` QLoRA SFT + DPO (or fallback RFT), merge weights, AWQ/FP8 quant, push to HF Hub |
| **serving (Colab bench)** | `envs/colab/requirements-vllm.txt` | Google Colab Pro **L4 (24GB)** | Pinned `vllm` (with `XGrammar`/`Outlines` multimodal support), `qwen-vl-utils`, `openai` | Pure `localhost` concurrency benchmark (Phase 3) & `cloudflared` tunnel for Phase 4 E2E test |
| **serving & live demo (Prod / Phase 5)** | `docker/Dockerfile.vllm` + `infra/modal/vllm_app.py` + `infra/modal/gateway_app.py` | Modal L4 (scale-to-zero) + Modal CPU + Qdrant Cloud 1GB + Redis Cloud 30MB | Official `vllm/vllm-openai:<pinned-tag>`, `modal`, `envs/app` | Production K8s GPU manifest & 24/7 free-tier Public Live Demo (Gateway + vLLM + optional Vercel/HF Spaces UI) |

---

## 4. Planned Repository Layout

```text
findoc-vlm/
├── AGENTS.md
├── README.md
├── .gitignore
├── .env.example
├── docker-compose.yml                  # Profiles: core, ingest, loadtest (with mem_limit)
├── docker-compose.selfhost.yml         # Optional 32GB+ machine override (Langfuse/MLflow local)
├── configs/
│   ├── wslconfig.example
│   ├── vn_tickers_aliases.json         # Curated VN ticker + company alias dictionary
│   └── eval_gate_thresholds.yaml       # Locked MLflow promotion thresholds (Phase 5)
├── envs/
│   ├── app/
│   ├── docling/
│   └── colab/
│       ├── requirements-colpali.txt
│       ├── requirements-unsloth.txt
│       └── requirements-vllm.txt
├── docker/
│   ├── Dockerfile.app
│   ├── Dockerfile.docling
│   └── Dockerfile.vllm
├── notebooks/                          # Thin launchers (~15-30 lines) for Google Colab Pro
│   ├── 01_colab_colpali_index.ipynb
│   ├── 02_colab_train_sft_dpo.ipynb
│   └── 03_colab_vllm_serve_bench.ipynb
├── docs/
│   ├── 00-master-architecture.md
│   ├── 01-contracts.md
│   ├── 02-data-and-eval-spec.md
│   ├── 03-infra-topology.md
│   └── phases/
│       ├── phase-0-scaffold.md
│       ├── phase-1-data-eval.md
│       ├── phase-2-multimodal.md
│       ├── phase-3-vlm-serving.md
│       ├── phase-4-llmops-prod.md
│       └── phase-5-mlops-k8s.md
├── ADR/
│   ├── 000-template.md
│   └── 001-hybrid-colab-cloud-free-tier.md
├── src/
│   ├── contracts/                      # Shared Pydantic schemas, constants, accounting verifier, normalizer
│   ├── data/                           # Dataset download, group-split, synthetic DPO + idempotent API cache
│   ├── eval/                           # Independent TEDS / Field F1 / JSON Validity / Retrieval metrics
│   ├── ingestion/                      # Pipeline A (Docling+BGE-M3), Pipeline B (ColPali), Celery tasks
│   ├── vectorstore/                    # Qdrant manager (HNSW, Scalar/Binary quant, exact ground truth)
│   ├── training/                       # Unsloth QLoRA SFT/DPO, merge, AWQ/FP8 quant CLIs
│   └── gateway/                        # FastAPI app, Redis Semantic Cache, Router, Gemini fallback, Langfuse
├── benchmarks/                         # Reproducible benchmark CLIs emitting reports/full/*.json & *.md
├── loadtest/                           # k6 / Locust scripts (Phase 4)
├── infra/
│   ├── helm/findoc-vlm/                # Helm chart (Phase 5)
│   ├── k8s/                            # kind-config.yaml & verify_kind.ps1 (Phase 5)
│   ├── modal/                          # vllm_app.py (L4) + gateway_app.py (CPU) public demo (Phase 5)
│   └── terraform/                      # Scope-locked R2/S3 artifact bucket IaC (Phase 5)
├── scripts/
│   └── seed_demo_cloud.py              # Seeds 300-500 VN30 pages to Qdrant Cloud 1GB & Redis Cloud 30MB
├── demo_ui/                            # Optional minimal Vercel/HF Spaces UI for Public Live Demo (Phase 5)
├── tests/                              # Unit, contract, and integration tests
└── reports/
    ├── smoke/                          # Git-ignored temporary smoke runs
    └── full/                           # Final provenance-stamped CV benchmark reports
```

---

## 5. CV Benchmark Matrix (Placeholder Targets)

Every script in `benchmarks/` MUST emit machine-readable JSON + Markdown matching the tables below, stamped with provenance metadata (`git_commit`, `dvc_data_hash`, `mode`, `gpu_type`, `sample_size`, `timestamp_utc`).

### Table 1 — Post-Training & Structured Extraction Benchmark (Phase 1 & Phase 3)
*Evaluated on held-out Multimodal Golden Test Set (`210` samples, locked `test_manifest.json` SHA `e103ec7e4d4460ee`, `mode=full`, `IMAGE_DPI=150`, `VLM_MIN_PIXELS=200704`, `VLM_MAX_PIXELS=1003520`, Colab `NVIDIA-L4-22GB`, `concurrency=8`, zero train/test leakage).*

| Model Variant | Unconstrained JSON Validity (%) | Constrained Field F1 | Table TEDS | Accounting Check Verified Rate (%) | Cost / 1,000 Pages (USD) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Base `Qwen2.5-VL-3B-Instruct` | `0.0%` | `0.1309` | `0.4628` (Struct `0.7510`) | `30.8% (4/13)` | `$0.7815` |
| Fine-tuned `Qwen2.5-VL-3B` (SFT + DPO) | `95.7%` | `0.6173` | `0.8982` (Struct `0.9214`) | `53.8% (7/13)` | `$1.3452` |
| Base `Qwen2.5-VL-7B-Instruct` | `0.0%` | `0.1408` | `0.4885` (Struct `0.8014`) | `76.9% (10/13)` | `$1.7825` |
| Fine-tuned `Qwen2.5-VL-7B` (SFT only, AWQ) | `96.7%` | `0.6678` | `0.9059` (Struct `0.9265`) | `46.2% (6/13)` | `$1.2384` |
| Fine-tuned `Qwen2.5-VL-7B` (SFT + DPO, AWQ) | **`96.7%`** | **`0.6771`** | **`0.9087`** (Struct **`0.9276`**) | `46.2% (6/13)` | `$1.2401` |
| Frontier API (`gemini-3.5-flash-lite`) | `99.0%` | `0.4480` | `0.7745` (Struct `0.8267`) | **`100.0% (13/13)`** | `$0.8784` |

### Table 2 — Pure vLLM GPU Serving Concurrency Benchmark (Phase 3)
*Measured on Colab Pro `localhost:8000` (zero tunnel RTT, `NVIDIA-L4-22GB`, `32/32` OK & `0` failed per level, `33,116` completion tokens/level) with `response_format={"type": "json_schema"}` enabled (`Heikapu/findoc-qwen2.5-vl-7b-sft-dpo-awq`, `AWQ_W4A16_ASYM`).*

| Model & Quantization | GPU | Concurrency | TTFT p50 (ms) | TTFT p95 (ms) | TPOT (ms/tok) | Throughput (tok/s) | Peak VRAM (GiB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen2.5-VL-7B` (`AWQ_W4A16_ASYM`) | Colab `NVIDIA-L4-22GB` | 1 | `819.41` | `869.97` | `19.42` | `49.75` | `19.81` |
| `Qwen2.5-VL-7B` (`AWQ_W4A16_ASYM`) | Colab `NVIDIA-L4-22GB` | 8 | `122.52` | `534.01` | `22.81` | `303.52` | `19.81` |
| `Qwen2.5-VL-7B` (`AWQ_W4A16_ASYM`) | Colab `NVIDIA-L4-22GB` | 32 | `890.56` | `1169.44` | `32.30` | **`663.22`** | `19.81` |

### Table 3 — Multimodal Retrieval Ablation: Pipeline A vs Pipeline B (Phase 2)
*Evaluated on Corpus A (`2,545` real PDF/image pages, `160` held-out queries: 80 Simple vs 80 Complex Nested/Scanned; Corpus A SHA `6261b96ff1f2d631`; Colab `Tesla-T4-15GB`; Recall@10: Pipeline A `0.2687`, Pipeline B `0.4813`).*

| Pipeline | Retrieval Recall@5 (Simple) | Retrieval Recall@5 (Nested/Scan) | MRR@10 | Avg Query Latency (ms) | Index Storage / RAM | GPU VRAM Needed |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Pipeline A: `Docling` (Table-Aware) + `BGE-M3` | `0.2250` | `0.2000` | `0.1348` | `6.97` (`p95 7.83`) | `198.6 MB` | `2.44 GiB` |
| Pipeline B: `vidore/colqwen2-v1.0` + Qdrant `MaxSim` (Binary Quant) | `0.4750` | `0.3625` | `0.3260` | `603.96` (`p95 818.50`) | `633.8 MB` | `4.55 GiB` |

### Table 4A — Qdrant Scale & Quantization Stress Benchmark (Phase 2)
*Evaluated on Corpus B (`100,000` chunks from `ocr_annual_financials`, SHA `f6a734d346570229`, `on_disk_payload=True`, Qdrant `v1.20.3` Docker `1536m` limit), `500` queries measured against Qdrant `exact=True` brute-force ground truth with sequential isolated restarts. (`docker stats` RSS excludes clean OS mmap page cache; `Scalar`/`Binary` pin `always_ram=True` quantized buffers.)*

| Qdrant Vector Config (`m=16, ef_construct=128`) | Recall@10 vs Exact | Qdrant Container RAM (MB) | Search Latency p95 (ms) | Index Build Time (s) |
| :--- | :---: | :---: | :---: | :---: |
| Full FP32 (No Quantization) | `0.9970` | `112.7` | `26.73` (`p50 16.21`) | `119.05` |
| Scalar Quantization (`INT8`, rescore) | `0.9868` | `215.7` | `30.95` (`p50 18.77`) | `112.52` |
| Binary Quantization (rescore oversampling=3.0) | `0.7490` | `130.9` | `32.83` (`p50 18.06`) | `105.52` |

### Table 4B — End-to-End Gateway & Semantic Cache Load Test (Phase 4)
*Measured via `k6` (`grafana/k6:0.55.0`, 50 VUs, 60s steady + 10s ramp-up + 10s ramp-down, `1,814` total requests, `0%` HTTP error, `0` cross-ticker leakage) against Local FastAPI Gateway (`:8080`, `Xenova/bge-m3` ONNX INT8) + Redis Stack (`volatile-lru`, pre-filtered `idx:findoc_semantic_cache`) + Qdrant (`103,538` chunks, Scalar INT8, `3.84 ms` retrieval p50) + Colab Pro L4 vLLM (`Heikapu/findoc-qwen2.5-vl-7b-sft-dpo-awq`) via `cloudflared` tunnel + Langfuse Cloud (`jp.cloud.langfuse.com`). Remaining `16.26%` uncached requests in Cache ON consist primarily of heavier multi-ticker `cache_bypass=True` comparisons (`83.74%` GPU call reduction; `48.64%` amortized per-request GPU cost reduction).*

| Scenario | Virtual Users | Cache Hit Rate (%) | RPS | E2E Latency p50 (ms) | E2E Latency p95 (ms) | Tunnel RTT p50 (ms) | Est. Cost Reduction (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Semantic Cache OFF | 50 | `0.0%` | `5.71` | `4089.89` | `36773.89` | `203.98` | `0.0%` |
| Semantic Cache ON (Threshold 0.92, Pre-filtered) | 50 | `83.74%` | `11.78` | `48.43` | `30570.74` | `181.50` | `48.64%` (`83.74%` GPU calls saved) |
