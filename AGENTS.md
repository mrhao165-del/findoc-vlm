# AGENTS.md — Hard Rules & Operating Protocol for FinDoc-VLM

> **MANDATORY:** Every AI Agent MUST read this file before creating, modifying, or executing any file in this repository. If any instruction here conflicts with a shortcut or assumption, **this file wins**.

---

## 1. Mission & Workflow Discipline

- This repository follows **Spec-Driven Development**. Architecture, contracts, evaluation formulas, and infrastructure boundaries are frozen in `docs/`.
- **Single-Phase Scope Rule:** Work on **only one Phase (or sub-phase)** at a time (`docs/phases/phase-X-*.md`). Never start Phase `X+1` until **every command in Phase `X`'s Verification Gate** passes with real, pasted terminal/Colab output.
- **3-Context Working Rule:** At the start of any coding session, load ONLY:
  1. `AGENTS.md` (this file)
  2. Relevant sections of `docs/01-contracts.md`
  3. The active `docs/phases/phase-X-*.md` file (and `docs/02-data-and-eval-spec.md` or `docs/03-infra-topology.md` only when referenced by that phase).

---

## 2. Anti-Hallucination & Integrity Rules (ZERO TOLERANCE)

1. **NO Silent Mocking or Fake Benchmarks:**
   - NEVER fabricate metric values, benchmark tables, latency numbers, or test outputs.
   - NEVER silently fall back to dummy embeddings, random vectors, stubbed LLM outputs, or mocked GPU calls when CUDA, Colab GPU, vLLM, or API keys are unavailable.
   - If required hardware or credentials are missing, **stop immediately**, raise a clear explicit error, and follow the active phase's *Failure & Escalation Policy*.
2. **Strict Separation of `--mode smoke` vs `--mode full`:**
   - Local development and CI validation MUST use `--mode smoke` (e.g., `<= 50` samples, `<= 100` pages, `<= 10` training steps).
   - Smoke outputs MUST be written to `reports/smoke/` and MUST NEVER overwrite `reports/full/` or the CV benchmark tables.
3. **Mandatory Provenance Metadata in Every Report:**
   - Every benchmark JSON/Markdown report MUST include:
     - `git_commit` (short SHA, plus `-dirty` flag if uncommitted changes exist)
     - `dvc_data_hash` (hash of the manifest/dataset version)
     - `mode` (`"smoke"` | `"full"`)
     - `gpu_type` (e.g., `"CPU"`, `"RTX-3050-4GB"`, `"Colab-T4-16GB"`, `"Colab-L4-24GB"`, `"Colab-A100-40GB"`, `"Modal-L4"`)
     - `sample_size` (exact integer)
     - `timestamp_utc` (ISO-8601 UTC)

---

## 3. Contract & Dependency Isolation Rules

1. **Contract-First Policy:**
   - `docs/01-contracts.md` is the **Single Source of Truth** for JSON schemas, deterministic accounting verification, Qdrant collections, FastAPI routes, Redis cache keys, vLLM structured outputs, and Langfuse span names.
   - NEVER rename a JSON field, API endpoint, Qdrant collection/payload key, or Langfuse span without **first updating `docs/01-contracts.md`** and logging an ADR if it is a breaking change.
2. **Strict Multi-Environment Isolation:**
   - NEVER merge all dependencies into a single root `requirements.txt`.
   - Respect the isolated environments defined in `docs/00-master-architecture.md`:
     - `envs/app/` — Local CPU FastAPI Gateway, Router, Redis Cache, Celery/ARQ, Langfuse SDK, eval/unit tests
     - `envs/docling/` — Local CPU / RTX 3050 4GB Docling/PaddleOCR + BGE-M3
     - `envs/colab/requirements-colpali.txt` — Colab Pro GPU ColPali/ColQwen2 indexing
     - `envs/colab/requirements-unsloth.txt` — Colab Pro GPU Unsloth QLoRA SFT/DPO + AWQ/FP8
     - `envs/colab/requirements-vllm.txt` — Colab Pro GPU vLLM serving + XGrammar/Outlines
     - `docker/` — Production Dockerfiles (Phase 5 / Modal / K8s)
3. **Image Resolution Parity Lock:**
   - ALWAYS import `IMAGE_DPI = 150`, `VLM_MIN_PIXELS = 200704` (`256 * 28 * 28`), and `VLM_MAX_PIXELS = 1003520` (`1280 * 28 * 28`) from shared constants (`src/contracts/constants.py`). NEVER hardcode conflicting pixel limits across training, vLLM serving, or Gateway preprocessing.

---

## 4. Hardware, Colab Pro & Cost Guardrails

1. **Local 16GB RAM Windows / WSL2 Protection:**
   - NEVER run `docker compose` stacks and a local `kind`/`k3s` Kubernetes cluster **at the same time**.
   - ALWAYS start Docker Compose using explicit profiles (`--profile core`, `--profile ingest`, `--profile loadtest`). Default telemetry uses **Langfuse Cloud** and **DagsHub MLflow** (Free Tier) — do NOT enable self-hosted ClickHouse/Langfuse on 16GB RAM.
   - Ensure every container in `docker-compose.yml` has an explicit `mem_limit`.
   - Local RTX 3050 (4GB VRAM) is ONLY for lightweight tasks (Docling/PaddleOCR/BGE-M3 small batches). Never attempt 3B/7B VLM training or vLLM serving on local GPU.
2. **Google Colab Pro Operating Rules (Thin-Notebook + Fast Local I/O):**
   - **Thin-Notebook Pattern:** NEVER put core Python logic inside `.ipynb` files. All training, indexing, and benchmark logic lives in versioned Python CLI scripts under `src/` and `benchmarks/`. Notebooks under `notebooks/` MUST remain thin launchers (~15–30 lines).
   - **No Docker on Colab:** Colab workloads MUST install via `envs/colab/requirements-*.txt` (`uv pip` or `pip`), not Docker images.
   - **Drive FUSE Protection:** NEVER read/write thousands of individual PNG images directly on `/content/drive/MyDrive/`. ALWAYS unpack datasets/images to fast ephemeral SSD `/content/work/` for training/indexing; sync ONLY compressed archives (`.tar`, `.parquet`), `.jsonl` logs/caches, and lightweight LoRA adapters/checkpoints (`save_steps=50`, `--resume`) back to Google Drive, and push merged/quantized weights to Hugging Face Hub.
   - **GPU Precision Guardrail:** Colab **T4** (Turing, compute capability 7.5) does NOT support native `bfloat16` or `FP8` — enforce `dtype=float16` or `INT4` on T4. Use `bfloat16` / `FP8` ONLY on **L4** or **A100**.
3. **Paid API Cost & Idempotency Guardrails (Google Gemini API):**
   - Every script invoking a paid API (baseline eval, synthetic data generation, or fallback stress tests) MUST support:
     - `--dry-run`: estimates token count and USD cost without making network calls.
     - `--max-budget-usd <float>`: hard circuit-breaker (default `3.0`) that aborts before exceeding the cap.
     - **Idempotent Local Response Cache:** SQLite or JSONL cache (`cache/api_responses.sqlite` or `.jsonl`) keyed by `sha256(model + prompt + image_hash + schema_hash)`. Check cache BEFORE every network request so interrupted runs resume at `$0` extra cost and schema updates never reuse stale cached outputs.
4. **Secrets & Git Hygiene:**
   - NEVER commit `.env`, API keys (`GEMINI_API_KEY`, `LANGFUSE_*`, `DAGSHUB_TOKEN`, `HF_TOKEN`), raw PDFs/PNGs, model weights, or binary files `> 10MB`.

---

## 5. Standard Commands (Updated as Phases Complete)

> Commands below become active as each Phase is implemented.

```powershell
# Phase 0 — Local lint, typecheck & contract unit tests (PowerShell)
ruff check src tests
mypy src/contracts
pytest tests/ -v

# Phase 0 — Start lightweight core stack (Qdrant + Redis Stack; Gateway added on :8080 in Phase 4)
docker compose --profile core up -d

# Phase 4 — Gateway healthcheck (PowerShell 5.1: always use curl.exe, not curl alias; port 8080)
curl.exe -fsS http://localhost:8080/health

# Phase 5 — Stop Docker Compose BEFORE starting kind K8s
docker compose --profile core --profile ingest --profile loadtest down

# Phase 1+ — Eval & retrieval smoke tests (active once benchmarks/ is created in Phase 1-2)
python -m benchmarks.eval_extraction --mode smoke --limit 20 --dry-run
python -m benchmarks.ablation_retrieval --mode smoke --limit 20
```

---

## 6. Architecture Decision Records (ADRs)

- Any significant pivot (e.g., switching from Unsloth Vision DPO to standard `peft + trl` or Rejection-Sampling Fine-Tuning, changing quantization bit-width, changing Qdrant index config) MUST be documented as a new numbered file in `ADR/` using `ADR/000-template.md` before merging code.
