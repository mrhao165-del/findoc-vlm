# FinDoc-VLM — Multimodal Financial Document Intelligence & LLMOps Platform

An end-to-end, Spec-Driven AI Engineering platform for **Vietnamese corporate financial statements (VN30 / VAS)** and **scanned invoices**, unifying all four production AI Engineering pillars with fully reproducible benchmarks:

1. **VLM Post-Training & High-Throughput GPU Serving:** Unsloth QLoRA (`SFT + DPO`) on `Qwen2.5-VL-3B/7B-Instruct`, AWQ W4A16 quantization preserving the vision tower, `vLLM` OpenAI-standard JSON Schema constrained decoding (`XGrammar`), and TTFT/TPOT/throughput concurrency benchmarks (`c=1, 8, 32`).
2. **Multimodal Document AI & Retrieval Ablation:** Head-to-head ablation of **Pipeline A** (`Docling` table-aware Markdown + `BGE-M3` ONNX INT8) vs **Pipeline B** (`vidore/colqwen2-v1.0` vision-native multi-vector `MaxSim`), plus deterministic 3-state VAS accounting verification (`verified` / `mismatch` / `not_applicable`).
3. **Production LLMOps, Semantic Caching & Scale:** Zero-PyTorch `FastAPI` AI Gateway (`:8080`), deterministic `QueryNormalizer` (VN30 alias resolution + currency `VND` collision guard + multi-ticker cache bypass), `Redis Stack` RediSearch pre-filtered Semantic Cache, accounting-driven Model Router with guarded `gemini-3.5-flash-lite` fallback, `Celery` async ingestion + DLQ, `Qdrant` at **103,538 chunks** (`on_disk_payload=True`, Scalar INT8), **Langfuse Cloud v3** tracing, and `k6` 50-VU load testing.
4. **MLOps, Kubernetes/Helm, Terraform & Automated Eval Gate:** Production Dockerfiles (`Dockerfile.app`, `Dockerfile.docling`, `Dockerfile.vllm`), 16 GB-safe **Helm chart** verified live on local `kind` Kubernetes + CI-validated NVIDIA GPU manifests (`kubeconform -strict`), **24/7 Free-Tier Public Live Demo** (`Modal` CPU Gateway + `Modal` L4 scale-to-zero vLLM + `Qdrant Cloud` + `Redis Cloud` + `Gradio` UI), scope-locked `Terraform` IaC (artifact bucket + least-privilege IAM only), and GitHub Actions **Automated Eval Gate** (`ADR/004`).

---

## Published Models & Live Artifacts

| Artifact | Link / Details |
| :--- | :--- |
| **Flagship Model (7B SFT+DPO AWQ)** | [`Heikapu/findoc-qwen2.5-vl-7b-sft-dpo-awq`](https://huggingface.co/Heikapu/findoc-qwen2.5-vl-7b-sft-dpo-awq) |
| **SFT Ablation Model (7B SFT AWQ)** | [`Heikapu/findoc-qwen2.5-vl-7b-sft-awq`](https://huggingface.co/Heikapu/findoc-qwen2.5-vl-7b-sft-awq) |
| **Edge Variant (3B SFT+DPO)** | [`Heikapu/findoc-qwen2.5-vl-3b-sft-dpo`](https://huggingface.co/Heikapu/findoc-qwen2.5-vl-3b-sft-dpo) |
| **Langfuse Cloud E2E Trace** | [7-span Waterfall Proof (`jp.cloud.langfuse.com`)](https://jp.cloud.langfuse.com/project/cmxpn7gx7001dad0ggbxbu81z/traces/a457c5bec9bb27cc86ce76f51bc5c13f) |
| **Full Benchmark Report** | [reports/full/FINAL_BENCHMARK_SUMMARY.md](reports/full/FINAL_BENCHMARK_SUMMARY.md) |
| **24/7 Public Live Demo** | Ready for Track 5C Modal deployment (`infra/modal/` + `demo_ui/app.py`) |

---

## System Architecture

```mermaid
flowchart LR
    User["Client / Gradio Demo UI"] --> GW["FastAPI AI Gateway (:8080)\nZero-PyTorch + BGE-M3 ONNX INT8"]
    GW --> NORM["QueryNormalizer\nVN30 Aliases + VND Unit Guard"]
    NORM --> RC["Redis Stack RediSearch\nPre-Filtered Semantic Cache\n(ticker, year, quarter, pipeline)"]
    RC -- "Hit (>=0.92, <50ms)" --> User
    RC -- "Miss / Multi-Ticker Bypass" --> QD["Qdrant (103,538 Chunks)\nScalar INT8 + on_disk_payload=True"]
    QD --> RT["Model Router"]
    RT --> VLLM["vLLM GPU (:8000)\nQwen2.5-VL-7B SFT+DPO AWQ\nXGrammar JSON Schema"]
    VLLM --> VER["Python Accounting Verifier\nverified / mismatch / not_applicable"]
    VER -- "mismatch / 5xx" --> GEM["Guarded Gemini Fallback\n(SQLite Cache + Budget Cap)"]
    GW -. "Async PDF Ingest" .-> CEL["Celery Worker + DLQ\n(Docling OCR + BGE-M3)"]
    CEL --> QD
    GW -. "7-Span Traces" .-> LF["Langfuse Cloud v3"]
```

---

## Verified Production Benchmarks (All 5 Tables — Zero Mock)

Full provenance & methodology: [reports/full/FINAL_BENCHMARK_SUMMARY.md](reports/full/FINAL_BENCHMARK_SUMMARY.md).

### Table 1: Fine-Tuning vs Prompting / Frontier API (`210` Held-out Pages, `NVIDIA-L4-22GB`)

| Model Variant | Unconstrained JSON Val. (%) | Field F1 (Constrained) | Table TEDS Full (Struct) | Accounting Verified (%) | Cost / 1K Pages ($) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Base Qwen2.5-VL-3B-Instruct | 0.0% | 0.1309 | 0.4628 (0.7510) | 30.8% (4/13) | $0.7815 |
| Fine-tuned Qwen2.5-VL-3B (SFT + DPO) | 95.7% | 0.6173 | 0.8982 (0.9214) | 53.8% (7/13) | $1.3452 |
| Base Qwen2.5-VL-7B-Instruct | 0.0% | 0.1408 | 0.4885 (0.8014) | 76.9% (10/13) | $1.7825 |
| Fine-tuned Qwen2.5-VL-7B (SFT only, AWQ) | 96.7% | 0.6678 | 0.9059 (0.9265) | 46.2% (6/13) | $1.2384 |
| **Fine-tuned Qwen2.5-VL-7B (SFT + DPO, AWQ) (Flagship)** | **96.7%** | **0.6771** | **0.9087 (0.9276)** | 46.2% (6/13) | $1.2401 |
| Frontier API (`gemini-3.5-flash-lite`) | 99.0% | 0.4480 | 0.7745 (0.8267) | 100.0% (13/13) | $0.8784 |

### Table 2: Pure Localhost vLLM Serving (`Heikapu/findoc-qwen2.5-vl-7b-sft-dpo-awq`, `AWQ_W4A16_ASYM`, `NVIDIA-L4-22GB`)

| Concurrency | Requests OK / Failed | TTFT p50 / p95 (ms) | TPOT (ms/tok) | Throughput (tok/s) | Peak VRAM (GiB) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 32 / 0 | 819.41 / 869.97 | 19.42 | 49.75 | 19.81 |
| 8 | 32 / 0 | 122.52 / 534.01 | 22.81 | 303.52 | 19.81 |
| **32** | **32 / 0** | **890.56 / 1169.44** | **32.30** | **663.22 (`13.3x`)** | **19.81** |

### Table 3: Multimodal Retrieval Ablation (`2,545` VN30 Pages, `160` Held-out Queries)

| Pipeline | Recall@5 (Simple / Nested / Overall) | MRR@10 | Avg / p95 Latency (ms) | Index RAM (MB) | Peak GPU VRAM (GiB) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Pipeline A** (Docling OCR + BGE-M3) | 0.2250 / 0.2000 / 0.2125 | 0.1348 | 6.97 / 7.83 | 198.59 | 2.44 |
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
| **Cache ON** (`50` VUs, `>=0.92`, pre-filtered) | 1242 (0.00%) | **83.74%** | **11.78 (`2.06x`)** | **48.43 (`84.4x` faster)** / 30570.74 | 181.50 | **0** | **48.64%** |

---

## Quickstart & Operations

### 1. Local Docker Compose Stack (16 GB RAM Safe)
```powershell
docker compose --profile core --profile ingest up -d
curl.exe -fsS http://127.0.0.1:8080/health
```

### 2. Local `kind` Kubernetes + Helm Verification (Stop Docker Compose First!)
```powershell
.\infra\k8s\verify_kind.ps1
```
Validates CPU Helm chart (`gateway` + HPA + probes, `celery-worker`, `qdrant` `on_disk_payload=true`, `redis-stack` `volatile-lru`) live on `kind` and tears down automatically to preserve RAM. Production NVIDIA GPU manifests (`infra/helm/findoc-vlm/values-gpu.yaml`) are validated in CI via `helm lint` + `kubeconform -strict`.

### 3. Automated CI/CD Eval Gate (Local MLflow & CI Reports — ADR-004)
```powershell
# Sync verified reports/full/*.json into local ./mlruns (@Staging) and validate promotion gate
.venv\Scripts\python.exe -m src.eval.mlflow_gate --sync-from-reports --source mlflow --dry-run

# Deterministic CI report gate (used in .github/workflows/infra-and-eval-gate.yml)
.venv\Scripts\python.exe -m src.eval.mlflow_gate --source reports --thresholds configs/eval_gate_thresholds.yaml --dry-run
```

### 4. 24/7 Free-Tier Public Live Demo (Modal + Qdrant Cloud + Redis Cloud + Gradio UI)
```powershell
# 1. Seed 300 curated VN30 pages to Qdrant Cloud (1 GB) & verify Redis Cloud RediSearch (30 MB)
.venv\Scripts\python.exe -m scripts.seed_demo_cloud --limit 300

# 2. Deploy protected scale-to-zero Modal L4 vLLM (--api-key + --enforce-eager) & CPU Gateway
modal deploy infra/modal/vllm_app.py
modal deploy infra/modal/gateway_app.py
```

---

## Spec-Driven Documentation Map

| Document | Purpose |
| :--- | :--- |
| [AGENTS.md](AGENTS.md) | Hard rules, anti-mocking policy, Colab Pro Thin-Notebook rules, cost guardrails |
| [docs/00-master-architecture.md](docs/00-master-architecture.md) | End-to-end architecture, environment isolation matrix, complete CV Benchmark Matrix |
| [docs/01-contracts.md](docs/01-contracts.md) | **Single Source of Truth:** Pydantic schemas, accounting check, QueryNormalizer, Qdrant, FastAPI, Redis, vLLM, Langfuse spans |
| [docs/02-data-and-eval-spec.md](docs/02-data-and-eval-spec.md) | Dual-corpus split, anti-leakage group split, TEDS/F1/Recall@10 formulas |
| [docs/03-infra-topology.md](docs/03-infra-topology.md) | Hybrid resource boundary: Local 16 GB laptop vs Colab Pro vs Cloud Free Tier vs Modal |
| [docs/phases/](docs/phases/) | 6 vertical-slice phase execution specs (`phase-0` through `phase-5`) |
| [ADR/](ADR/) | Architecture Decision Records (`ADR-001` through `ADR-004`) |
