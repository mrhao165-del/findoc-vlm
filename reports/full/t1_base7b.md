# Extraction Baseline Report — `vllm:Qwen/Qwen2.5-VL-7B-Instruct` (`--mode full`)

- **Git Commit:** `dd789bf` (dirty=True)
- **DVC / Manifest SHA:** `e103ec7e4d4460ee`
- **GPU / Runtime:** `NVIDIA-L4-22GB` | **Samples:** `210`
- **Pixel Parity:** `IMAGE_DPI=150`, `VLM_MIN_PIXELS=200704`, `VLM_MAX_PIXELS=1003520`
- **Timestamp UTC:** `2026-12-16T08:17:20.255475Z`

| Eval Style | JSON Validity (%) | Field F1 | TEDS-Struct | TEDS-Full | Accounting Verified (%) | Cost / 1K Pages ($) | Cache Hits / Calls |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `unconstrained` | 0.0% | 0.1312 | 0.7456 | 0.4588 | 53.8% (7/13) | $1.4439 | 210 hits / 0 new |
| `constrained` | N/A (constrained) | 0.1408 | 0.8014 | 0.4885 | 76.9% (10/13) | $1.7825 | 189 hits / 21 new |
