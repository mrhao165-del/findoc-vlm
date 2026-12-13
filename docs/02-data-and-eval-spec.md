# 02 — Data Governance, Dual-Corpus Split & Evaluation Specification

> **RULE:** All dataset preparation, anti-leakage splits, synthetic DPO pair construction, and benchmark scoring MUST follow this document. The Eval Harness (`src/eval/`) MUST run independently BEFORE training or building RAG.

---

## 1. Dual-Corpus Architecture (Mandatory Separation)

To prevent out-of-memory failures and wasted Colab Pro Compute Units while delivering both **authentic multimodal ablation** and **100K+ vector scale benchmarks**, datasets are strictly split into two purpose-built corpora:

| Corpus | Primary Sources | Scale | Modality | Used In |
| :--- | :--- | :--- | :--- | :--- |
| **Corpus A: Multimodal Extraction & Retrieval Ablation** | `WuanHP/VietFinTab`, `ngnquan/ViFinTab`, `naver-clova-ix/cord-v2` (invoices) + **selective VN30/HOSE PDFs (~30–50 tickers) from `tinixai/ocr_annual_financials/pdf_files/`** *(see `ADR/002-dataset-selection.md`; NEVER bulk-download the ~194 GB repo)* | **Train:** 2,000–4,000 pages/tables<br>**Val:** 300–500<br>**Golden Test:** 150–250 (stratified: simple vs nested/scanned)<br>**Retrieval Pool:** 1,000–3,000 real PDF/PNG pages (`IMAGE_DPI=150`) | **Real PDFs & PNG images** + structured ground-truth JSON / HTML tables | Phase 1 (Baseline Eval), Phase 2 (Pipeline A vs Pipeline B ColPali Ablation — Table 3), Phase 3 (SFT + DPO Training & Table 1) |
| **Corpus B: Production Scale & Quantization Stress Test** | `tinixai/ocr_annual_financials/ocr_results/` (~1,500 VN stock tickers, 2015–2025, selective `hf_hub_download` streaming) | **100,000–150,000** table-aware text chunks | OCR text / Markdown tables + `ticker`, `fiscal_year` metadata | Phase 2 (Qdrant HNSW + Full vs Scalar INT8 vs Binary Quantization — Table 4A), Phase 4 (100K Gateway + Semantic Cache Load Test — Table 4B) |

**Why this separation is mandatory:**
- `tinixai/ocr_annual_financials` provides OCR text rather than raw PDF page images.
- `ColPali` generates ~1,024 multi-vectors per page: indexing 100K pages would require ~51 GB FP32 RAM and 10+ hours on Colab L4. Indexing **1,000–3,000 real PDF pages** takes ~10–15 minutes on Colab L4 and ~30–50 MB RAM with Binary Quantization, giving an honest head-to-head Pipeline A vs B comparison.

---

## 2. Anti-Leakage Group Splitting & DVC Governance

Random page-level or table-level `train_test_split` is **STRICTLY FORBIDDEN** because tables from the same financial statement share identical layouts, company names, and overlapping fiscal years.

### 2.1 Splitting Rules
1. **Group Key:** Compute `group_id = canonical_company_ticker` (mapping historical aliases such as `MB -> MBB`, `VIN -> VIC`, `VTB -> CTG`) when known, else `document_id` (derived from source PDF filename / report hash). Deduplicate exact `image_sha256` matches BEFORE splitting.
2. **Zero Group Overlap:** All pages/tables belonging to the same `group_id` MUST reside exclusively in `train`, `val`, OR `test`. Assert `set(train_groups) & set(test_groups) == set()` in unit tests (`tests/test_data_splits.py`).
3. **Temporal Holdout (for Multi-Year VN30 PDFs):** When the same company spans multiple years in Corpus A retrieval/QA evaluation, reserve the latest available year (e.g., `2024` / `2025`) strictly for `test` when possible, or hold out entire tickers.
4. **DVC Manifests:** Store deterministic split manifests at:
   - `data/processed/splits/train_manifest.json`
   - `data/processed/splits/val_manifest.json`
   - `data/processed/splits/test_manifest.json`
   - `data/processed/splits/corpus_b_100k_manifest.json`
   Track raw/processed archives with `dvc add` synced to **DagsHub DVC Remote**.

---

## 3. Vietnamese Financial Number Normalization (`src/eval/vn_number_normalizer.py`)

Before computing Field F1 or running `accounting_check`, ALL raw numeric strings MUST pass through the deterministic Vietnamese financial normalizer:

1. **Parentheses Negatives:** `(123.456)` or `(123,456)` -> `-123456.0`.
2. **Dash / Empty Zeroes:** `"-"`, `"–"`, `"—"`, `""` -> `None` (distinguish explicit `0` from missing/blank cell).
3. **Vietnamese vs English Thousand/Decimal Separators:**
   - Standard Vietnamese VAS reports use `.` as thousand separator and `,` as decimal separator (`1.234.567,89` -> `1234567.89`).
   - English/mixed exports use `,` as thousand separator and `.` as decimal (`1,234,567.89` -> `1234567.89`).
   - Heuristic rule (unit-tested on 20+ edge cases):
     - If both `.` and `,` appear: the rightmost separator is decimal, the other is thousands.
     - If multiple `.` appear (e.g. `1.234.567`): `.` is thousands.
     - If a single `.` is followed by exactly 3 digits in a `VND` integer report (`500.000`): treat `.` as thousands unless `currency_unit == "billion_VND"` and document-level convention indicates decimal.
4. **Unit Canonicalization:** Normalize comparing figures to the same `currency_unit` (`VND`, `thousand_VND`, `million_VND`, `billion_VND`) before numeric comparison; treat relative error `<= 1e-4` (or `<= 0.5%` for accounting check totals) as exact match.

---

## 4. Evaluation Metrics & Formulas (`src/eval/`)

### 4.1 Extraction Metrics (Table 1 — Phase 1 & Phase 3)
> **Canonical Table 1 Golden Test Manifest Lock:** Every Table 1 row (`gemini-3.5-flash-lite`, `Base 3B`, `SFT+DPO 3B`, `Base 7B`, `SFT 7B`, `SFT+DPO 7B`) MUST be evaluated on the exact held-out **`data/processed/splits/test_manifest.json` (`210` labeled samples, `manifest_sha256: e103ec7e4d4460ee...`)** for 100% apples-to-apples comparison. `benchmarks/eval_extraction.py` MUST normalize Windows/Linux `image_path` separators (`\\` -> `/`) and run vLLM variants in a single consolidated Colab L4 session using bounded `--concurrency` continuous batching (Phase 3 Step 0).

1. **Unconstrained JSON Validity (%):**
   - Run model with structured decoding **OFF** (`response_format=None`).
   - Percentage of test samples whose raw output parses cleanly as JSON AND validates against `FinancialExtraction` Pydantic v2 schema.
   - *Purpose:* Proves SFT+DPO improves native instruction & schema adherence over Base model.
2. **Constrained Field F1:**
   - Run model with structured decoding **ON** (`response_format={"type": "json_schema"}` via `to_strict_json_schema(FinancialExtraction)`).
   - Compute micro-F1 over extracted `(normalized_label_or_code, normalized_period, canonical_numeric_value)` triples, `ReportedTotals` fields (anchored strictly to `primary_period_label`), and top-level metadata fields (`company_ticker`, `fiscal_year`, `statement_type`, `currency_unit`).
   - **Matching Rules (Fairness across Zero-Shot API & Fine-Tuned Models):**
     - Line-item label matching MUST prioritize Unicode-NFC normalized `label_vi` (lowercase, collapsed whitespace) whenever both `code` strings are not present, falling back to `label_norm` ONLY when `label_vi` is empty (preventing English snake_case `label_norm` translations from masking exact `label_vi` matches).
     - For `StatementType.INVOICE` (e.g., `cord-v2` single receipts lacking accounting period columns), empty `period_label` (`""`) and `"receipt"` are normalized as equivalent (`"invoice_receipt"`).
3. **Table TEDS (Tree-Edit-Distance-based Similarity):**
   - Convert ground-truth and predicted `line_items` into canonical HTML `<table><tr><td>...</td></tr></table>` trees.
   - Compute PubTabNet-standard TEDS using `apted`:
     $$\text{TEDS}(T_a, T_b) = 1 - \frac{\text{EditDist}(T_a, T_b)}{\max(|T_a|, |T_b|)}$$
   - Report both **TEDS-Struct** (structure only) and **TEDS-Full** (structure + normalized cell values).
4. **Accounting Check Verified Rate (%):**
   - Evaluated ONLY over the subset of Golden Test pages where ground-truth `accounting_check == "verified"` (i.e., excluding `not_applicable` partial pages).
   - Percentage of those pages for which the predicted extraction ALSO achieves `accounting_check.status == "verified"`.
5. **Cost per 1,000 Pages (USD):**
   - For Gemini API: `(total_input_tokens * input_rate + total_output_tokens * output_rate) / sample_size * 1000`.
   - For self-hosted vLLM on L4: `(total_inference_gpu_seconds / 3600 * L4_hourly_reference_usd) / sample_size * 1000` (explicitly stating reference L4 hourly rate, e.g. `$0.80/hr`, in report metadata).

### 4.2 Multimodal Retrieval Metrics (Table 3 — Phase 2, Corpus A)
- Evaluated on a curated **100–200 query multimodal retrieval test set** linked to ground-truth `(doc_id, page_num)` pairs in Corpus A, stratified into:
  - `simple`: digital PDF tables with clean gridlines
  - `nested_or_scanned`: multi-header nested tables, scanned/skewed pages, or dense bilingual layouts
- Metrics: **Recall@5**, **Recall@10**, **MRR@10**, **Avg Query Latency (ms)**, **Index RAM (MB)**, **Peak GPU VRAM (GiB)**.

### 4.3 Scale & Quantization Vector Search Recall@10 (Table 4A — Phase 2, Corpus B 100K+)
Because `tinixai/ocr_annual_financials` (100K–150K chunks) does not include exhaustive human relevance labels for all chunks:
- Select **500 deterministic benchmark queries** (sampled financial questions + ticker/metric queries embedded with `BGE-M3`).
- **Ground Truth (`exact=True`):** Run brute-force exact search (`SearchParams(exact=True)`) on the **Full FP32** Qdrant collection to obtain exact top-10 point IDs $G_q$.
- **Quantized ANN Recall@10:** For each config (`FP32 HNSW`, `Scalar INT8 HNSW + rescore`, `Binary HNSW + oversampling=3.0 + rescore`), retrieve top-10 IDs $R_q$ and compute:
  $$\text{Recall@10} = \frac{1}{|Q|} \sum_{q \in Q} \frac{|R_q \cap G_q|}{10}$$
- Record Qdrant container RSS memory (`docker stats --no-stream`), p95 search latency (ms), and index build time (s).

---

## 5. Controlled Synthetic DPO Pair Construction (Phase 3)

Do NOT ask an Agent to invent trivial synthetic errors (like corrupting a closing brace). Rejected completions MUST reflect **real failure modes of the Base VLM**:

1. **Generate Candidates:** Run Base `Qwen2.5-VL-3B` / `7B` on `train_manifest.json` pages (at `temperature=0.3` and `0.7`).
2. **Mine Real Rejected Completions:** Automatically flag outputs that fail any of:
   - Deterministic `accounting_check.status == "mismatch"` (sum/balance sheet mismatch)
   - Column/period shift (e.g., swapping `2023` and `2024` column values vs ground truth)
   - Currency unit mistake (`VND` vs `million_VND`)
   - Field F1 `< 0.85` or TEDS `< 0.85` against ground truth
3. **Construct Verified Chosen Completions:**
   - Use human-verified ground-truth JSON from `VietFinTab` / `ViFinTab` converted to `FinancialExtraction`.
   - For pages needing schema enrichment (e.g., invoices/VN30 PDFs), distill using **Google Gemini API (`gemini-2.5-pro` / `gemini-2.5-flash`)** guarded by:
     - `--dry-run` + `--max-budget-usd`
     - **Idempotent cache** keyed by `sha256(model + prompt + image_hash + schema_hash)`
     - Acceptance filter: KEEP teacher output ONLY if `FinancialExtraction` validates AND `accounting_check.status != "mismatch"` AND cross-check against ground-truth numbers passes.
4. **Target Size:** 1,500–3,000 `(image, prompt, chosen_json, rejected_json)` preference pairs, strictly restricted to `train_manifest.json` groups (zero test leakage).

---

## 6. Mandatory Report Provenance Schema

Every JSON report under `reports/smoke/` or `reports/full/` MUST wrap results in this top-level metadata header:

```json
{
  "provenance": {
    "git_commit": "a1b2c3d",
    "git_dirty": false,
    "dvc_data_hash": "md5-of-manifest",
    "mode": "smoke | full",
    "gpu_type": "Colab-L4-24GB",
    "sample_size": 200,
    "image_dpi": 150,
    "vlm_min_pixels": 200704,
    "vlm_max_pixels": 1003520,
    "timestamp_utc": "2026-12-13T04:00:00Z"
  },
  "metrics": {}
}
```
