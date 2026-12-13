# Phase 1: Data Pipeline (DVC), Anti-Leakage Splits & Baseline Eval Harness

## 1. Objective
Build the reproducible Dual-Corpus data ingestion & group-split pipeline managed by **DVC (DagsHub remote)**, implement the independent Evaluation Harness (`TEDS`, `Field F1`, Vietnamese number normalization, `Unconstrained JSON Validity %`, `Accounting Check Verified Rate`), and record **Baseline #0** on the Golden Test Set using **Google Gemini API** (`gemini-3.5-flash-lite`) and Base `Qwen2.5-VL-3B` (Colab Pro) logged to **DagsHub MLflow**.

## 2. Scope Boundary
- **IN SCOPE:**
  - Dataset download & canonicalization scripts for **Corpus A** (`WuanHP/VietFinTab`, `ngnquan/ViFinTab`, `naver-clova-ix/cord-v2` invoices, + selective VN30 PDF subset from `tinixai/ocr_annual_financials/pdf_files/` rendered at `IMAGE_DPI=150`, per `ADR/002-dataset-selection.md`) and **Corpus B** (`tinixai/ocr_annual_financials/ocr_results/` selective streaming manifest for 100K–150K chunks — NEVER bulk-downloading the ~194 GB repo)
  - Anti-leakage Group Split by `company_ticker` / `document_id` + DVC tracking (`dvc.yaml` / `.dvc`)
  - Independent `src/eval/` package: Vietnamese numeric normalizer, HTML table builder + `apted` TEDS scorer, Field F1 scorer, extraction evaluator CLI (`benchmarks/eval_extraction.py`)
  - Baseline #0 runs: `--mode smoke` locally (Gemini API with `--dry-run`, `--max-budget-usd`, idempotent cache) and `--mode full` (Gemini API + Base `Qwen2.5-VL-3B` via thin Colab launcher) logged to **DagsHub MLflow**
- **OUT OF SCOPE:**
  - DO NOT build Docling/ColPali retrieval or index into Qdrant yet (Phase 2)
  - DO NOT run Unsloth fine-tuning or vLLM concurrency benchmarks yet (Phase 3)
  - DO NOT touch FastAPI Gateway, Redis Cache, or Kubernetes (Phases 4–5)

## 3. Contracts & Dependencies
- Adhere strictly to `docs/01-contracts.md#financial-schema`, `#constants` (`IMAGE_DPI = 150`, `VLM_MIN_PIXELS`, `VLM_MAX_PIXELS`), and `docs/02-data-and-eval-spec.md`.
- Every Gemini API script MUST enforce `--dry-run`, `--max-budget-usd` (default `$3.0`), and `src/contracts/api_cache.py` (`sha256(model + prompt + image_hash + schema_hash)`).
- Every report emitted MUST contain full provenance metadata (`git_commit`, `dvc_data_hash`, `mode`, `gpu_type`, `sample_size`, `timestamp_utc`).

## 4. Files to Create / Modify
- `dvc.yaml` (Create — stages: `prepare_corpus_a`, `prepare_corpus_b`, `split_manifests`)
- `src/data/__init__.py` (Create)
- `src/data/prepare_corpus_a.py` (Create — selective download & normalization of `VietFinTab`/`ViFinTab`/`cord-v2` + targeted VN30 PDFs from `tinixai/ocr_annual_financials/pdf_files/` at `IMAGE_DPI=150`, bounded to `VLM_MIN_PIXELS..VLM_MAX_PIXELS`)
- `src/data/prepare_corpus_b.py` (Create — selective `hf_hub_download` streaming of 100K–150K table-aware chunks from `tinixai/ocr_annual_financials/ocr_results/` with `ticker` & `fiscal_year`, never downloading full ~194 GB repo)
- `src/data/group_split.py` (Create — strict zero-overlap split by `company_ticker` / `document_id`, writing `data/processed/splits/*.json`)
- `src/eval/__init__.py` (Create)
- `src/eval/vn_number_normalizer.py` (Create — handles `1.234.567,89`, `1,234,567.89`, `(123.456)`, `-`, unit scaling)
- `src/eval/teds.py` (Create — PubTabNet TEDS via `apted`, returning `teds_struct` and `teds_full`)
- `src/eval/metrics.py` (Create — Unconstrained JSON Validity %, Constrained Field F1, Accounting Verified Rate, Cost / 1K pages)
- `benchmarks/eval_extraction.py` (Create — CLI supporting `--provider gemini|vllm|hf_local`, `--mode smoke|full`, `--constrained/--unconstrained`, `--dry-run`, `--max-budget-usd`, logging metrics to DagsHub MLflow)
- `tests/test_vn_number_normalizer.py` (Create — 20+ Vietnamese financial number edge cases)
- `tests/test_teds_and_metrics.py` (Create)
- `tests/test_data_splits.py` (Create — asserts zero `group_id` leakage across train/val/test)

## 5. Implementation Steps
1. Implement and unit-test `vn_number_normalizer.py`, `teds.py`, and `metrics.py` completely offline on fixture JSON/HTML tables first.
2. Implement `prepare_corpus_a.py`, `prepare_corpus_b.py`, and `group_split.py`; wire into `dvc.yaml` and configure DagsHub DVC remote (supports `--mode smoke --limit 50` for fast local test).
3. Implement `benchmarks/eval_extraction.py` integrating `src/contracts/api_cache.py` (for Gemini API), deterministic `verify_accounting`, dual unconstrained/constrained evaluation, provenance header, and **DagsHub MLflow** run logging.
4. Run `--mode smoke --limit 20 --dry-run` locally to verify estimated API cost before sending a single paid call.
5. Run `--mode full` baseline for `gemini-3.5-flash-lite` (local with idempotent cache) and Base `Qwen2.5-VL-3B` (Colab Pro L4 via thin notebook) and record Baseline #0 in `reports/full/phase1_baseline.md` + DagsHub MLflow.

## 6. Verification Gate
The Agent MUST run and paste verbatim outputs:
- `pytest tests/test_vn_number_normalizer.py tests/test_teds_and_metrics.py tests/test_data_splits.py -v` (100% pass, zero leakage verified)
- `python -m src.data.group_split --mode smoke --verify-no-leakage` (outputs exact group counts and `leakage_count=0`)
- `python -m benchmarks.eval_extraction --provider gemini --mode smoke --limit 20 --dry-run` (prints token & USD estimate without network calls)
- `python -m benchmarks.eval_extraction --provider gemini --mode smoke --limit 20 --max-budget-usd 0.50` (generates `reports/smoke/eval_gemini_smoke.json` with valid provenance metadata; re-running the exact same command hits 20/20 local cache entries at `$0.00` marginal cost!)
- For Phase 1 Full Sign-off (user runs on Colab Pro / local with API key): `reports/full/phase1_baseline.md` populated with real Baseline #0 rows for Table 1 and visible in DagsHub MLflow.

## 7. Failure & Escalation Policy
- If a Hugging Face dataset repo is gated, renamed, or temporarily unavailable: STOP, report the exact HTTP/HF error, and propose an ADR before substituting an alternative dataset. NEVER generate fake financial tables to bypass a broken download.
- If `GEMINI_API_KEY` is not configured in `.env`: run `--dry-run` and offline unit tests, then stop and instruct the user to configure `.env` rather than mocking API responses.
- If DagsHub `MLFLOW_TRACKING_URI` is not yet configured in `.env`: explicitly log a notice and fall back to local `./mlruns` (`ADR/002-dataset-selection.md`) until remote tracking is enabled.
