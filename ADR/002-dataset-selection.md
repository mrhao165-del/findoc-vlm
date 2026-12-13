# ADR-002: Corpus A Ungated Dataset Selection & Selective HF Download Guardrail

- **Date:** 2026-12-13
- **Status:** Accepted
- **Phase:** Phase 1
- **Author:** Dang Gia Hao

## Context
During Phase 1 live probing against the Hugging Face Hub API (`https://huggingface.co/api/datasets/*`):
1. `5CD-AI/Viet-OCR-VQA-flash2` is **`gated=manual`** (and `5CD-AI/Viet-OCR-VQA` returns `401 Unauthorized`), blocking reproducible zero-friction downloads without manual maintainer approval and user tokens.
2. `WuanHP/VietFinTab` (`gated=False`) contains 10,383 financial table samples across 13 Vietnamese tickers (`EVF, FPT, HAG, HPG, MB, PVD, PVS, SSI, TPB, VIN, VJC, VNM, VTB`), of which 1,000 samples have `has_content_label=True` paired with Pascal VOC XML (`structures/*.xml`) and OCR word bounding boxes (`contents/*.json`).
3. `ngnquan/ViFinTab` (`gated=False`) provides 1,981 train + 481 validation real financial statement table images (`train.parquet`, `valid.parquet`).
4. `tinixai/ocr_annual_financials` (`gated=False`) hosts **both** OCR extracted texts (`ocr_results/`) and audited multi-page corporate PDFs (`pdf_files/` across 1,000+ VN tickers including `VNM, HPG, FPT, VCB, MWG, VIC, GAS, VND`), totaling **~194 GB** across the full repository.
5. `naver-clova-ix/cord-v2` (`gated=False`) provides 800 train / 100 validation / 100 test structured receipt/invoice images with explicit `sub_total`, `tax`, and `total` labels matching `StatementType.INVOICE`.

## Decision
1. **Replace `5CD-AI/Viet-OCR-VQA-flash2`** in Corpus A with ungated public datasets:
   - `WuanHP/VietFinTab` + `ngnquan/ViFinTab` for Vietnamese financial tables,
   - Selective VN30 corporate PDFs (~30–50 tickers) from `tinixai/ocr_annual_financials/pdf_files/`,
   - `naver-clova-ix/cord-v2` for structured invoice extraction (`StatementType.INVOICE`).
2. **Enforce Selective Download Guardrail (194 GB Protection):**
   - Strictly PROHIBIT full `snapshot_download` or bulk cloning of `tinixai/ocr_annual_financials`.
   - `prepare_corpus_a.py` and `prepare_corpus_b.py` MUST enumerate files via `HfApi.list_repo_tree` / `allow_patterns` and fetch ONLY the exact targeted subset of VN30 PDFs or streaming `*_extracted.txt` files via `hf_hub_download` bounded by `--limit`.
3. **Deterministic Geometric Reconstruction for `VietFinTab`:**
   - Reconstruct canonical HTML `<table>` trees and `FinancialExtraction` JSON directly from Pascal VOC XML structure boxes intersected with OCR bounding boxes (zero-LLM, reproducible), canonicalizing historical ticker codes (`MB -> MBB`, `VIN -> VIC`, `VTB -> CTG`) prior to group-splitting.
4. **Local MLflow Fallback When DagsHub Unconfigured:**
   - When `MLFLOW_TRACKING_URI` is unset, empty, or still the `.env.example` placeholder (`<username>`), evaluation/training scripts log an explicit notice and fall back to local `./mlruns` (`file://.../mlruns`) until DagsHub credentials are provided.
5. **Gemini Structured Output Compatibility (`gemini-3.5-flash-lite` + `response_json_schema`):**
   - Live API probing showed `gemini-2.5-flash` returns `404 NOT_FOUND` for new accounts (directing callers to `gemini-3.5-flash-lite`), and `response_schema` rejects `additionalProperties` whereas `response_json_schema=to_strict_json_schema(FinancialExtraction)` validates cleanly with `thinking_config=None`. Default baseline/fallback model is locked to `gemini-3.5-flash-lite`.

## Alternatives Considered
1. **Wait for manual approval on `5CD-AI/Viet-OCR-VQA-flash2`:** Rejected because gated datasets break automated CI/reproducibility for external reviewers and recruiters cloning the repo.
2. **Scrape corporate PDFs from third-party investor portals:** Rejected due to brittle URLs/anti-bot gates when `tinixai/ocr_annual_financials/pdf_files/` already provides clean, versioned VN30 audited PDFs on Hugging Face Hub.
3. **Bulk-download `tinixai/ocr_annual_financials` (~194 GB):** Rejected — exceeds available local 477 GB laptop SSD and Colab ephemeral storage limits.

## Consequences
- **Positive:** 100% public, reproducible, zero-gate Corpus A & Corpus B pipelines safe for a 477 GB laptop SSD and 16 GB RAM.
- **Negative / Trade-offs:** Invoice subset (`cord-v2`) uses English/Indonesian receipt formatting rather than Vietnamese VAT invoices (acceptable for Phase 1 `StatementType.INVOICE` numeric/schema verification; Vietnamese VAT samples can be optionally added later if needed).
- **Contract / Spec Updates Required:** Updated `docs/02-data-and-eval-spec.md`, `docs/phases/phase-1-data-eval.md`, and `.gitignore`.
