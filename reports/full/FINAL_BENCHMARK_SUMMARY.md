# FinDoc-VLM — Final Verified Benchmark Summary (All 5 Production Tables)

> **Audit Guarantee:** Generated programmatically by `scripts/build_final_summary.py` exclusively from `mode="full"` JSON artifacts in `reports/full/`. Zero mock values.

## Provenance & Published Artifacts

- **Held-out Extraction Split (`Table 1`):** `210` pages (`dvc_data_hash=e103ec7e4d4460ee`, `IMAGE_DPI=150`, `VLM_MIN_PIXELS=200704`, `VLM_MAX_PIXELS=1003520`)
- **Public Hugging Face Models:**
  - Flagship: [`Heikapu/findoc-qwen2.5-vl-7b-sft-dpo-awq`](https://huggingface.co/Heikapu/findoc-qwen2.5-vl-7b-sft-dpo-awq)
  - SFT Ablation: [`Heikapu/findoc-qwen2.5-vl-7b-sft-awq`](https://huggingface.co/Heikapu/findoc-qwen2.5-vl-7b-sft-awq)
  - 3B Edge Variant: [`Heikapu/findoc-qwen2.5-vl-3b-sft-dpo`](https://huggingface.co/Heikapu/findoc-qwen2.5-vl-3b-sft-dpo)
- **Langfuse Cloud Trace Proof:** `https://jp.cloud.langfuse.com/project/cmxpn7gx7001dad0ggbxbu81z/traces/a457c5bec9bb27cc86ce76f51bc5c13f`

---

## Table 1: Fine-tuning vs Prompting / Frontier API (`210` Held-out Pages, `NVIDIA-L4-22GB`)

| Model Variant | Unconstrained JSON Val. (%) | Field F1 (Constrained) | Table TEDS Full (Struct) | Accounting Verified (%) | Cost / 1K Pages ($) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Base Qwen2.5-VL-3B-Instruct | 0.0% | 0.1309 | 0.4628 (0.7510) | 30.8% (4/13) | $0.7815 |
| Fine-tuned Qwen2.5-VL-3B (SFT + DPO) | 95.7% | 0.6173 | 0.8982 (0.9214) | 53.8% (7/13) | $1.3452 |
| Base Qwen2.5-VL-7B-Instruct | 0.0% | 0.1408 | 0.4885 (0.8014) | 76.9% (10/13) | $1.7825 |
| Fine-tuned Qwen2.5-VL-7B (SFT only, AWQ) | 96.7% | 0.6678 | 0.9059 (0.9265) | 46.2% (6/13) | $1.2384 |
| **Fine-tuned Qwen2.5-VL-7B (SFT + DPO, AWQ) (Flagship)** | 96.7% | 0.6771 | 0.9087 (0.9276) | 46.2% (6/13) | $1.2401 |
| Frontier API (gemini-3.5-flash-lite) | 99.0% | 0.4480 | 0.7745 (0.8267) | 100.0% (13/13) | $0.8784 |

---

## Table 2: Pure Localhost vLLM Serving & Quantization (`Heikapu/findoc-qwen2.5-vl-7b-sft-dpo-awq`, `AWQ_W4A16_ASYM`, `NVIDIA-L4-22GB`)

| Concurrency | Requests OK / Failed | TTFT p50 / p95 (ms) | TPOT (ms/tok) | Throughput (tok/s) | Peak VRAM (GiB) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 32 / 0 | 819.41 / 869.97 | 19.42 | 49.75 | 19.81 |
| 8 | 32 / 0 | 122.52 / 534.01 | 22.81 | 303.52 | 19.81 |
| 32 | 32 / 0 | 890.56 / 1169.44 | 32.30 | 663.22 | 19.81 |

---

## Table 3: Multimodal Retrieval Ablation (`2545` VN30 Pages, `160` Held-out Queries)

| Pipeline | Recall@5 (Simple) | Recall@5 (Nested) | Recall@5 (Overall) | MRR@10 | Avg / p95 Query Latency (ms) | Index RAM (MB) | Peak GPU VRAM (GiB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Pipeline A** (Docling OCR + BGE-M3) | 0.2250 | 0.2000 | 0.2125 | 0.1348 | 6.97 / 7.83 | 198.59 | 2.44 |
| **Pipeline B** (vidore/colqwen2-v1.0 MaxSim) | 0.4750 | 0.3625 | 0.4188 | 0.3260 | 603.96 / 818.50 | 633.79 | 4.55 |

---

## Table 4A: Vector DB Scale & Quantization (`100,000` Chunks, `500` Queries vs Exact Brute-Force)

| Quantization Profile | Recall@10 vs Exact | Qdrant RAM (MB) | Search Latency p50 / p95 (ms) | Index Build (s) |
| :--- | :---: | :---: | :---: | :---: |
| Full FP32 (`on_disk=False`) | 0.9970 | 112.7 | 16.21 / 26.73 | 119.05 |
| **Scalar INT8 (`on_disk=True`, `always_ram=True`)** | 0.9868 | 215.7 | 18.77 / 30.95 | 112.52 |
| Binary (`on_disk=True`, `always_ram=True`, `rescore=True`) | 0.7490 | 130.9 | 18.06 / 32.83 | 105.52 |

---

## Table 4B: End-to-End LLMOps Gateway Load Test (`50` VUs, `103,538` Indexed Chunks, `k6`)

| Scenario | Requests (Fail Rate) | Cache Hit (%) | RPS | E2E p50 / p95 (ms) | Tunnel RTT p50 (ms) | Cross-Ticker Leakage | Amortized Cost Reduction |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Cache OFF** (`50` VUs) | 572 (0.00%) | 0.00% | 5.71 | 4089.89 / 36773.89 | 203.98 | 0 | Baseline |
| **Cache ON** (`50` VUs, `>=0.92`, pre-filtered) | 1242 (0.00%) | **83.74%** | **11.78** (2.06x) | **48.43** (84.4x faster) / 30570.74 | 181.50 | **0** | **48.64%** |

---

## Key Engineering Takeaways

1. **Small Fine-Tuned VLM Beats Frontier API on Domain Tables:** `Qwen2.5-VL-7B (SFT + DPO, AWQ)` improves Field F1 by **+53.6 pts** over Base 7B (`0.1408 -> 0.6771`) and outperforms `gemini-3.5-flash-lite` by **+22.9 pts** (`0.6771 vs 0.4480`) and **+13.4 pts** on Table TEDS (`0.9087 vs 0.7745`), while jumping raw unconstrained JSON validity from **`0.0%` to `96.7%`**.
2. **Continuous Batching Throughput Scaling:** Under vLLM AWQ W4A16 on a single L4 GPU, throughput scales **`13.3x`** (`49.75 -> 663.22 tok/s`) from `c=1` to `c=32` with `0` failed requests and stable `19.81 GiB` VRAM.
3. **Vision-Native vs OCR Retrieval Trade-off:** `ColQwen2` nearly doubles Recall@5 over Docling OCR + BGE-M3 (`0.4188 vs 0.2125`, MRR@10 `0.3260 vs 0.1348`) on complex Vietnamese PDF tables, while OCR + BGE-M3 Scalar INT8 scales to `100K+` chunks in `215.7 MB` RAM at `18.77 ms` p50 latency (`0.9868` Recall@10 vs Exact).
4. **Zero-Leakage Pre-Filtered Semantic Cache:** Under `50` concurrent VUs, RediSearch metadata-scoped semantic caching achieves **`83.74%`** hit rate, cuts median latency **`84.4x`** (`4089.9 ms -> 48.4 ms`), doubles throughput (`2.06x`), and records **`0` cross-ticker leakages** across `1,814` total requests.
