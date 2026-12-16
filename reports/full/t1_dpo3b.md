# Extraction Baseline Report — `vllm:Heikapu/findoc-qwen2.5-vl-3b-sft-dpo` (`--mode full`)

- **Git Commit:** `dd789bf` (dirty=True)
- **DVC / Manifest SHA:** `e103ec7e4d4460ee`
- **GPU / Runtime:** `NVIDIA-L4-22GB` | **Samples:** `210`
- **Pixel Parity:** `IMAGE_DPI=150`, `VLM_MIN_PIXELS=200704`, `VLM_MAX_PIXELS=1003520`
- **Timestamp UTC:** `2026-12-16T06:59:25.492240Z`

| Eval Style | JSON Validity (%) | Field F1 | TEDS-Struct | TEDS-Full | Accounting Verified (%) | Cost / 1K Pages ($) | Cache Hits / Calls |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `unconstrained` | 95.7% | 0.6166 | 0.9126 | 0.8895 | 46.2% (6/13) | $1.3459 | 0 hits / 210 new |
| `constrained` | N/A (constrained) | 0.6173 | 0.9214 | 0.8982 | 53.8% (7/13) | $1.3452 | 0 hits / 210 new |
