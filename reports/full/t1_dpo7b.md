# Extraction Baseline Report — `vllm:Heikapu/findoc-qwen2.5-vl-7b-sft-dpo-awq` (`--mode full`)

- **Git Commit:** `dd789bf` (dirty=True)
- **DVC / Manifest SHA:** `e103ec7e4d4460ee`
- **GPU / Runtime:** `NVIDIA-L4-22GB` | **Samples:** `210`
- **Pixel Parity:** `IMAGE_DPI=150`, `VLM_MIN_PIXELS=200704`, `VLM_MAX_PIXELS=1003520`
- **Timestamp UTC:** `2026-12-16T09:41:40.565884Z`

| Eval Style | JSON Validity (%) | Field F1 | TEDS-Struct | TEDS-Full | Accounting Verified (%) | Cost / 1K Pages ($) | Cache Hits / Calls |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `unconstrained` | 96.7% | 0.6758 | 0.9251 | 0.9058 | 38.5% (5/13) | $1.2393 | 0 hits / 210 new |
| `constrained` | N/A (constrained) | 0.6771 | 0.9276 | 0.9087 | 46.2% (6/13) | $1.2401 | 0 hits / 210 new |
