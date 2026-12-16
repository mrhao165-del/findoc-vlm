# Pure Localhost vLLM Serving Benchmark — Table 2 (`--mode full`)

- **Model:** `Heikapu/findoc-qwen2.5-vl-7b-sft-dpo-awq` (`AWQ_W4A16_ASYM`) | **GPU:** `NVIDIA-L4-22GB`
- **Git Commit:** `dd789bf` (dirty=True)
- **Pixel Parity:** `IMAGE_DPI=150`, `VLM_MIN_PIXELS=200704`, `VLM_MAX_PIXELS=1003520`
- **Timestamp UTC:** `2026-12-16T05:45:36.927567Z`

| Model & Quantization | GPU | Concurrency | TTFT p50 (ms) | TTFT p95 (ms) | TPOT (ms/tok) | Throughput (tok/s) | Peak VRAM (GiB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Heikapu/findoc-qwen2.5-vl-7b-sft-dpo-awq` (AWQ_W4A16_ASYM) | `NVIDIA-L4-22GB` | 1 | 819.41 | 869.97 | 19.42 | 49.75 | 19.81 |
| `Heikapu/findoc-qwen2.5-vl-7b-sft-dpo-awq` (AWQ_W4A16_ASYM) | `NVIDIA-L4-22GB` | 8 | 122.52 | 534.01 | 22.81 | 303.52 | 19.81 |
| `Heikapu/findoc-qwen2.5-vl-7b-sft-dpo-awq` (AWQ_W4A16_ASYM) | `NVIDIA-L4-22GB` | 32 | 890.56 | 1169.44 | 32.30 | 663.22 | 19.81 |
