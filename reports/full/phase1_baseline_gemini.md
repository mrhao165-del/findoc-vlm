# Extraction Baseline Report — `gemini:gemini-3.5-flash-lite` (`--mode full`)

- **Git Commit:** `5674499` (dirty=True)
- **DVC / Manifest SHA:** `e103ec7e4d4460ee`
- **GPU / Runtime:** `CPU-API` | **Samples:** `210`
- **Pixel Parity:** `IMAGE_DPI=150`, `VLM_MIN_PIXELS=200704`, `VLM_MAX_PIXELS=1003520`
- **Timestamp UTC:** `2026-12-13T08:14:29.598016Z`

| Eval Style | JSON Validity (%) | Field F1 | TEDS-Struct | TEDS-Full | Accounting Verified (%) | Cost / 1K Pages ($) | Cache Hits / Calls |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `unconstrained` | 99.0% | 0.4379 | 0.8240 | 0.7760 | 100.0% (13/13) | $0.9314 | 1 hits / 209 new |
| `constrained` | N/A (constrained) | 0.4480 | 0.8267 | 0.7745 | 100.0% (13/13) | $0.8784 | 1 hits / 209 new |
