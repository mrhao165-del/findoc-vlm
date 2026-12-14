# Qdrant Scale & Quantization Stress Benchmark — Table 4A (`--mode full`)

- **Git Commit:** `fba2199` (dirty=False)
- **Corpus B SHA:** `f6a734d346570229` | **Vectors:** `100000` | **Queries:** `500` (`exact=True` GT)
- **Timestamp UTC:** `2026-12-14T09:48:10.126273Z`

| Qdrant Config (`m=16, ef_construct=128`, sequential isolated RAM) | Recall@10 vs Exact | Qdrant RSS RAM (MB) | Search p50 (ms) | Search p95 (ms) | Build Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Full FP32 (`on_disk=False`, No Quantization) | 0.9970 | 112.7 | 16.21 | 26.73 | 119.05 |
| Scalar INT8 (`on_disk=True`, `always_ram=True`, rescore) | 0.9868 | 215.7 | 18.77 | 30.95 | 112.52 |
| Binary (`on_disk=True`, `always_ram=True`, oversampling=3.0 + rescore) | 0.7490 | 130.9 | 18.06 | 32.83 | 105.52 |
