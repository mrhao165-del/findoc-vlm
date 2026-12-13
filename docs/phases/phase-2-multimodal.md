# Phase 2: Multimodal Retrieval Ablation (Pipeline A vs B) & 100K Qdrant Scale

## 1. Objective
Build and benchmark two competing multimodal retrieval pipelines head-to-head on **Corpus A** (1,000–3,000 real PDF/image pages) — **Pipeline A** (`Docling`/`PaddleOCR` table-aware Markdown + `BGE-M3`) vs **Pipeline B** (`ColPali`/`ColQwen2` multi-vector visual retrieval + Qdrant `MaxSim` Binary Quantization) — AND execute the **100K–150K chunk Qdrant Scale & Quantization Stress Test** on **Corpus B** (`on_disk_payload=True`, Recall@10 vs Qdrant `exact=True` brute-force ground truth).

## 2. Scope Boundary
- **IN SCOPE:**
  - `src/vectorstore/qdrant_manager.py`: creates & manages `findoc_ocr_chunks` and `findoc_vision_pages` with `on_disk_payload=True`, payload indexes, HNSW (`m`, `ef_construct`), `quantization: none | scalar | binary`, and `exact=True` ground-truth search helper
  - Pipeline A (`envs/docling/`): `Docling` (with `PaddleOCR` fallback for scanned pages) -> **table-aware chunking** (preserves full Markdown table + header row + currency unit in single chunk; NEVER splits tables blindly with `RecursiveCharacterTextSplitter`) -> `BGE-M3` (1024-dim)
  - Pipeline B (`envs/colab/requirements-colpali.txt` + `notebooks/01_colab_colpali_index.ipynb`): PDF -> PNG (`IMAGE_DPI=150`) on `/content/work/` -> `ColPali`/`ColQwen2` multi-vectors (128-dim) -> Qdrant `MaxSim` + Binary Quantization -> snapshot export
  - Benchmark scripts populating **Table 3** (Pipeline A vs B: Simple vs Nested/Scanned tables) and **Table 4A** (100K chunks: Full FP32 vs Scalar INT8 vs Binary Quantization Recall@10 vs `exact=True`, RAM MB, p95 latency)
- **OUT OF SCOPE:**
  - DO NOT modify FastAPI Gateway or Redis Semantic Cache (Phase 4)
  - DO NOT train or serve Qwen2.5-VL yet (Phase 3)
  - DO NOT run ColPali on Corpus B (100K text-only chunks)
  - DO NOT write Helm/Terraform (Phase 5)

## 3. Contracts & Dependencies
- Strictly obey Qdrant collection names, vector configs, `on_disk_payload=True`, payload fields, and Online Query Encoder Parity (`Xenova/bge-m3/onnx/model_quantized.onnx` vs `BAAI/bge-m3` FP32: `min_cosine >= 0.975`, `mean_cosine >= 0.980`, per `ADR/003`) in `docs/01-contracts.md#qdrant-schema` and `#query-encoder-contract`.
- Strictly obey Corpus A vs Corpus B separation and `exact=True` Recall@10 ground-truth definition in `docs/02-data-and-eval-spec.md`.
- Run Pipeline A in `envs/docling/` (local CPU or RTX 3050 4GB for smoke; Colab T4 `dtype=float16` for 100K `BGE-M3` batch embedding).
- Run Pipeline B in Google Colab Pro **L4 (24GB)** via Thin-Notebook `notebooks/01_colab_colpali_index.ipynb` using fast `/content/work/` local SSD scratch.

## 4. Files to Create / Modify
- `src/vectorstore/__init__.py` (Create)
- `src/vectorstore/qdrant_manager.py` (Create)
- `src/ingestion/__init__.py` (Create)
- `src/ingestion/table_chunker.py` (Create — table-aware Markdown chunker preserving headers & units)
- `src/ingestion/ocr_pipeline.py` (Create — Pipeline A: Docling/PaddleOCR + table_chunker + BGE-M3)
- `src/ingestion/vision_pipeline.py` (Create — Pipeline B: 150 DPI PDF rendering + ColPali multi-vector batch indexer + Qdrant snapshot saver)
- `notebooks/01_colab_colpali_index.ipynb` (Create — Thin launcher <= 30 lines for Colab Pro L4 & T4 `BGE-M3` 100K embedding)
- `benchmarks/ablation_retrieval.py` (Create — Table 3: Pipeline A vs B on Corpus A Simple vs Nested/Scanned)
- `benchmarks/bench_qdrant_scale.py` (Create — Table 4A: 100K Corpus B Full vs Scalar INT8 vs Binary vs `exact=True`)
- `tests/test_table_chunker.py` (Create — verifies tables & headers are never severed mid-table)
- `src/vectorstore/bge_onnx_encoder.py` (Create — lightweight `onnxruntime` INT8 `BAAI/bge-m3` query encoder shared with `envs/app/` Gateway & Semantic Cache, zero PyTorch dependency)
- `tests/test_retrieval_contracts.py` (Create — verifies Qdrant collection schema, `on_disk_payload=True`, payload fields, MaxSim config, and `BGE-M3` ONNX INT8 parity `min_cosine >= 0.975`, `mean_cosine >= 0.980` per `ADR/003`)

## 5. Implementation Steps
1. Implement `src/vectorstore/qdrant_manager.py` supporting collection creation, `on_disk_payload=True`, payload indexes (`ticker`, `fiscal_year`, `doc_id`, `pipeline_type`), quantization switching (`none`, `scalar`, `binary`), and `exact=True` ground-truth search.
2. Implement `src/ingestion/table_chunker.py` and `src/ingestion/ocr_pipeline.py` (Pipeline A) with strict table-preservation tests.
3. Implement `src/ingestion/vision_pipeline.py` (Pipeline B) and the thin Colab launcher `notebooks/01_colab_colpali_index.ipynb` unpacking images to `/content/work/` and exporting compact Qdrant snapshots to Google Drive.
4. Implement `benchmarks/ablation_retrieval.py` (Table 3) and `benchmarks/bench_qdrant_scale.py` (Table 4A), logging metrics + RAM (`docker stats`) + provenance headers to JSON/Markdown and DagsHub MLflow.
5. Run local `--mode smoke` verification; then execute `--mode full` batch embedding (`BGE-M3` 100K on Colab T4 `float16`, `ColPali` 1K–3K on Colab L4 `bfloat16`), restore snapshots into local Qdrant (`docker compose --profile core up -d`), and generate `reports/full/phase2_ablation.md` and `reports/full/phase2_qdrant_scale.md`.

## 6. Verification Gate
The Agent MUST run and paste verbatim outputs:
- `pytest tests/test_table_chunker.py tests/test_retrieval_contracts.py -v` (100% pass)
- `python -m benchmarks.ablation_retrieval --mode smoke --limit 20 --pipeline ocr` (runs end-to-end against local Qdrant, validates indexed point count & payload schema, creates `reports/smoke/phase2_ablation.json`)
- `python -m benchmarks.bench_qdrant_scale --mode smoke --limit 1000` (computes Recall@10 vs `exact=True` across `none`/`scalar`/`binary` and logs Qdrant RSS memory)
- For Phase 2 Full Sign-off (after Colab batch jobs): `reports/full/phase2_ablation.md` (Table 3) and `reports/full/phase2_qdrant_scale.md` (Table 4A, 100K+ vectors running inside local Qdrant `< 1.5 GiB` RAM) generated and logged to DagsHub MLflow.

## 7. Failure & Escalation Policy
- If local RTX 3050 (4 GB VRAM) cannot load `ColPali`: NEVER replace ColPali with random or dummy vectors. Verify `vision_pipeline.py` CLI argument parsing & unit tests locally, then hand off `notebooks/01_colab_colpali_index.ipynb` with exact Colab Pro L4 commands for the user to run.
- If `Docling` struggles on heavily skewed scanned Vietnamese invoices during smoke test, enable `PaddleOCR` fallback inside `envs/docling/` and record the exact OCR config in an ADR so Pipeline A remains a strong, honest baseline.
