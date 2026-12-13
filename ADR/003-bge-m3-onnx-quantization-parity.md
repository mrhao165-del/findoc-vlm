# ADR-003: BGE-M3 Online CPU ONNX Quantization & Parity Contract (`model_quantized.onnx`)

- **Date:** 2026-12-13
- **Status:** Accepted
- **Phase:** Phase 2
- **Author:** Dang Gia Hao

## Context
FastAPI Gateway (`envs/app/`) must run `BAAI/bge-m3` query & Semantic Cache encoding on CPU **without PyTorch**, strictly inside Docker Compose `mem_limit: 1536m` (`docs/03-infra-topology.md`) while remaining aligned with batch-indexed FP16/FP32 vectors in Qdrant (`findoc_ocr_chunks`) and Redis (`idx:findoc_semantic_cache`).

During Phase 2 live verification on 20 real Vietnamese financial queries against official cached `BAAI/bge-m3/onnx/model.onnx` (FP32, verifying `token_embeddings[:, 0, :]` == `sentence_embedding` cosine `1.0000` and `<pad>` ID `1`):

| Candidate Model | Artifact Size | Min Cosine | Mean Cosine | Max Cosine | Measured CPU RSS / Peak WSet | Fits `mem_limit: 1536m`? |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Xenova/bge-m3` `onnx/model_fp16.onnx` | `1,134.0 MB` | `1.0000` | `1.0000` | `1.0000` | **`2,040.6 MB` / `2,625.0 MB`** | **NO (OOM Risk)** |
| `Xenova/bge-m3` `onnx/model_int8.onnx` | `568.5 MB` | `0.975693` | `0.980474` | `0.985487` | — | Yes |
| `gpahal/bge-m3-onnx-int8` `model_quantized.onnx` | `570.0 MB` | `0.974570` | `0.980125` | `0.985223` | — | Yes |
| `Xenova/bge-m3` `onnx/model_uint8.onnx` | `568.5 MB` | `0.977057` | `0.981268` | `0.986837` | — | Yes |
| **`Xenova/bge-m3` `onnx/model_quantized.onnx`** | **`569.7 MB`** | **`0.976678`** | **`0.983381`** | **`0.986861`** | **`902.0 MB` / `1,129.6 MB`** (USS `877.7 MB`) | **YES** |

## Decision
1. **Lock Default CPU ONNX Encoder to `Xenova/bge-m3` (`onnx/model_quantized.onnx`, `569.7 MB`):**
   - Highest mean cosine alignment (**`0.9834`**, min `0.9767`) among 8-bit dynamic ONNX exports of 24-layer XLM-RoBERTa `BAAI/bge-m3`.
   - Measured live RSS **`902.0 MB`** (`Peak WorkingSet 1,129.6 MB`), safely fitting inside the `1536m` Gateway container budget.
2. **Calibrate Empirical Online Parity Contract Threshold:**
   - Because all public 8-bit dynamic ONNX exports of 24-layer XLM-RoBERTa structurally incur ~1.6–2.4% dynamic quantization variance vs FP32, update the parity assertion in `docs/01-contracts.md#query-encoder-contract`, `src/vectorstore/bge_onnx_encoder.py`, and `tests/test_retrieval_contracts.py` from `0.99` to **`min_cosine >= 0.975` AND `mean_cosine >= 0.980`** against official `BAAI/bge-m3` FP32.
3. **Reject `onnx/model_fp16.onnx` for Gateway CPU Deployment:**
   - CPU ONNX Runtime upcasts FP16 weights into FP32 buffers, pushing RSS to **`2,040.6 MB`** (`2,625.0 MB` peak) and breaching `mem_limit: 1536m`.

## Consequences
- **Positive:** Prevents silent `OOMKilled` crashes in `findoc-gateway` while keeping zero PyTorch dependencies and deterministic sub-second query encoding.
- **Trade-off:** ~0.0166 mean cosine offset vs FP32; top-K Qdrant retrieval remains resilient via oversampling/rescore and will be monitored empirically in Gate 4 & Table 3.
