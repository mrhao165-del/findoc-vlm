# FinDoc-VLM — Multimodal Financial Document Intelligence & LLMOps Platform

An end-to-end, Spec-Driven AI Engineering platform for **Vietnamese corporate financial statements and scanned invoices**, integrating four production AI Engineering pillars:

1. **VLM Post-Training & High-Throughput GPU Serving:** Unsloth QLoRA (`SFT + DPO`) on `Qwen2.5-VL-3B/7B-Instruct`, AWQ/FP8 quantization, `vLLM` serving with OpenAI-standard JSON Schema constrained decoding (`XGrammar`/`Outlines`), and TTFT/TPOT/throughput concurrency benchmarks.
2. **Multimodal Document AI & Retrieval Ablation:** Head-to-head ablation of **Pipeline A** (`Docling`/`PaddleOCR` table-aware Markdown + `BGE-M3`) vs **Pipeline B** (`ColPali`/`ColQwen2` vision-native multi-vector retrieval + `MaxSim`), plus deterministic accounting sanity verification (`verified` / `mismatch` / `not_applicable`).
3. **Production LLMOps, Observability, Semantic Caching & Scale:** `FastAPI` AI Gateway, deterministic `QueryNormalizer` + `Redis Stack` metadata pre-filtered Semantic Cache, confidence/accounting-driven Model Router with **Google Gemini API** fallback, `Celery/ARQ` async ingestion with DLQ, `Qdrant` at **100K–150K+ chunks** (`on_disk_payload=True`, HNSW + Scalar/Binary Quantization), **Langfuse Cloud** tracing, and `k6`/`Locust` load testing.
4. **MLOps & Cloud Infrastructure:** `DVC` data versioning (group-split anti-leakage), **DagsHub MLflow** experiment tracking & model registry, `Kubernetes`/`Helm` (`kind` local CPU validation + GPU manifests for Modal/cloud), scope-locked `Terraform` IaC, and GitHub Actions automated Eval Gate.

---

## Spec-Driven Documentation Map

| Document | Purpose |
| :--- | :--- |
| [AGENTS.md](AGENTS.md) | Hard rules, anti-mocking policy, Colab Pro Thin-Notebook rules, cost guardrails |
| [docs/00-master-architecture.md](docs/00-master-architecture.md) | End-to-end architecture, environment isolation matrix, CV Benchmark Matrix placeholders |
| [docs/01-contracts.md](docs/01-contracts.md) | **Single Source of Truth:** Pydantic schemas, accounting check, QueryNormalizer, Qdrant, FastAPI, Redis, vLLM, Langfuse spans |
| [docs/02-data-and-eval-spec.md](docs/02-data-and-eval-spec.md) | Dual-corpus split (`VietFinTab`/`ViFinTab`/PDFs vs 100K `ocr_annual_financials`), anti-leakage group split, TEDS/F1/Recall@10 formulas |
| [docs/03-infra-topology.md](docs/03-infra-topology.md) | Hybrid resource boundary: Local 16GB Windows laptop vs Google Colab Pro (T4/L4/A100) vs Cloud Free Tier vs Modal |
| [docs/phases/](docs/phases/) | 6 vertical-slice phase execution specs (`phase-0` through `phase-5`) with Verification Gates |
| [ADR/](ADR/) | Architecture Decision Records |

---

## Safe AI-Agent Execution Workflow

1. **Commit Spec First:** Commit `AGENTS.md`, `docs/`, `ADR/`, `configs/`, and `.gitignore` before writing any application code.
2. **3-Context Rule per Session:** Give the AI Agent ONLY: `AGENTS.md`, the relevant section(s) of `docs/01-contracts.md`, and the single active `docs/phases/phase-X-*.md`.
3. **Gate Before Advance:** Never combine two phases in one session. Move to Phase `X+1` only after every command in Phase `X`'s **Verification Gate** passes with real output.
