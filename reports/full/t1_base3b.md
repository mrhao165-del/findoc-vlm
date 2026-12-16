# Extraction Baseline Report — `vllm:Qwen/Qwen2.5-VL-3B-Instruct` (`--mode full`)

- **Git Commit:** `dd789bf` (dirty=True)
- **DVC / Manifest SHA:** `e103ec7e4d4460ee`
- **GPU / Runtime:** `NVIDIA-L4-22GB` | **Samples:** `210`
- **Pixel Parity:** `IMAGE_DPI=150`, `VLM_MIN_PIXELS=200704`, `VLM_MAX_PIXELS=1003520`
- **Timestamp UTC:** `2026-12-16T06:12:34.344548Z`

| Eval Style | JSON Validity (%) | Field F1 | TEDS-Struct | TEDS-Full | Accounting Verified (%) | Cost / 1K Pages ($) | Cache Hits / Calls |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `unconstrained` | 0.0% | 0.1193 | 0.5016 | 0.3127 | 23.1% (3/13) | $0.7103 | 0 hits / 210 new |
| `constrained` | N/A (constrained) | 0.1309 | 0.7510 | 0.4628 | 30.8% (4/13) | $0.7815 | 0 hits / 210 new |
