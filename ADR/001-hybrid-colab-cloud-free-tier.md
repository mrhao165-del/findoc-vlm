# ADR-001: Hybrid Local 16GB + Google Colab Pro + Cloud Free Tier Architecture

- **Date:** 2026-12-13
- **Status:** Accepted
- **Phase:** Phase 0 (Founding Architecture)
- **Author:** Dang Gia Hao

## Context
The target development machine is a Windows laptop with an Intel i7-11800H CPU, **16 GB RAM (15.7 GB usable)**, **NVIDIA RTX 3050 Laptop GPU (4 GB VRAM)**, and a 477 GB SSD, paired with a **Google Colab Pro** subscription (T4 / L4 / A100 GPUs).

Running all FinDoc-VLM services locally (Docker Desktop + Langfuse v3 with ClickHouse/Postgres + local MLflow + Qdrant + Redis + Celery + `kind` Kubernetes) would exceed 16 GB RAM and crash WSL2. Meanwhile, Colab Pro does not run Docker containers and uses an ephemeral filesystem with throttled Google Drive FUSE I/O.

## Decision
1. **Observability & Tracking on Cloud Free Tier:** Use **Langfuse Cloud** (Free Tier) and **DagsHub MLflow + DVC Remote** (Free Tier) as the default backends instead of self-hosting ClickHouse/Postgres/MLflow locally.
2. **Strict Local RAM Budgeting:** Cap WSL2 at `memory=8GB` (`configs/wslconfig.example`), isolate Docker Compose services via profiles (`core`, `ingest`, `loadtest`) with explicit `mem_limit`, enable Qdrant `on_disk_payload=True`, and prohibit running Docker Compose and `kind` Kubernetes simultaneously.
3. **Google Colab Pro as Thin-Notebook Batch GPU Engine:** Keep 100% of logic in versioned Python CLIs (`src/`, `benchmarks/`) launched by thin notebooks (`notebooks/`), installing dependencies via `envs/colab/requirements-*.txt`. Unpack working datasets to ephemeral `/content/work/` SSD and sync only compressed archives, logs, and LoRA adapters to Google Drive and Hugging Face Hub.
4. **Frontier API Baseline & Fallback:** Lock **Google Gemini API** (`gemini-2.5-flash` / `gemini-2.5-pro`) as the Frontier API baseline (Table 1) and Router fallback (Phase 4), guarded by `--dry-run`, `--max-budget-usd`, and a `sha256` idempotent response cache.
5. **Dual-Corpus Separation:** Benchmark Pipeline A vs Pipeline B (ColPali) on a 1,000–3,000 real PDF/image corpus, while benchmarking Qdrant scale + quantization (HNSW, Full vs Scalar INT8 vs Binary) on a 100,000–150,000 text-chunk corpus (`tinixai/ocr_annual_financials`).
6. **24/7 Free-Tier Public Live Demo (Phase 5):** Host an always-on portfolio demo using **Modal** (CPU `gateway_app.py` + L4 scale-to-zero `vllm_app.py`, `max_containers=1`), **Qdrant Cloud (1 GB Free Tier, 300–500 curated VN30 pages)**, and **Redis Cloud (30 MB Free Tier with RediSearch enabled — explicitly NOT Upstash Redis, which lacks `FT.CREATE`/`FT.SEARCH`)**, protected by `DEMO_MODE=true` rate limits and `X-Demo-Admin-Key`.

## Alternatives Considered
1. **Self-host Langfuse + MLflow locally on 16GB RAM:** Rejected due to guaranteed WSL2 memory pressure (~5–6 GB overhead for Langfuse v3 stack alone).
2. **Rent 24/7 RunPod GPU for all phases:** Rejected to minimize cost by maximizing existing Colab Pro Compute Units, reserving Modal ($30/mo free serverless credit) only for the Phase 5 live demo if needed.
3. **Run ColPali over 100K pages:** Rejected because 100K pages × ~1,024 multi-vectors would require ~51 GB FP32 RAM and 10+ hours of L4 GPU compute, while `ocr_annual_financials` is primarily OCR text.

## Consequences
- **Positive:** Zero OOM crashes on 16 GB Windows laptop; minimal Colab Pro Compute Unit burn; public Langfuse/DagsHub dashboards can be linked directly on CV/README.
- **Negative / Trade-offs:** Requires maintaining both `envs/colab/requirements-*.txt` and Phase 5 `Dockerfile` specs, plus using `cloudflared` tunnel during Phase 4 end-to-end load tests against Colab vLLM (mitigated by logging `tunnel_rtt_ms` separately and running pure Phase 3 vLLM benchmarks on Colab `localhost`).
- **Contract / Spec Updates Required:** Reflected across `AGENTS.md`, `docs/00-master-architecture.md`, `docs/01-contracts.md`, `docs/02-data-and-eval-spec.md`, and `docs/03-infra-topology.md`.
