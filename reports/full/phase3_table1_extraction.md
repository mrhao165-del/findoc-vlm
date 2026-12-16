# Table 1 — Post-Training & Structured Extraction Benchmark (full)

- **Git Commit:** `dd789bf` (dirty=True)
- **Locked Test Manifest SHA:** `e103ec7e4d4460ee` | **Samples:** `210`
- **Pixel Parity:** `IMAGE_DPI=150`, `VLM_MIN_PIXELS=200704`, `VLM_MAX_PIXELS=1003520`
- **Timestamp UTC:** `2026-12-16T09:41:40.565884Z`

| Model Variant | Unconstrained JSON Validity (%) | Constrained Field F1 | Table TEDS (Full / Struct) | Accounting Check Verified Rate (%) | Cost / 1,000 Pages (USD) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Frontier API (gemini-3.5-flash-lite) | 99.0% | 0.4480 | 0.7745 (Struct 0.8267) | 100.0% (13/13) | $0.8784 |
| Base Qwen2.5-VL-3B-Instruct | 0.0% | 0.1309 | 0.4628 (Struct 0.7510) | 30.8% (4/13) | $0.7815 |
| Fine-tuned Qwen2.5-VL-3B (SFT + DPO) | 95.7% | 0.6173 | 0.8982 (Struct 0.9214) | 53.8% (7/13) | $1.3452 |
| Base Qwen2.5-VL-7B-Instruct | 0.0% | 0.1408 | 0.4885 (Struct 0.8014) | 76.9% (10/13) | $1.7825 |
| Fine-tuned Qwen2.5-VL-7B (SFT only, AWQ) | 96.7% | 0.6678 | 0.9059 (Struct 0.9265) | 46.2% (6/13) | $1.2384 |
| Fine-tuned Qwen2.5-VL-7B (SFT + DPO, AWQ) | 96.7% | 0.6771 | 0.9087 (Struct 0.9276) | 46.2% (6/13) | $1.2401 |
