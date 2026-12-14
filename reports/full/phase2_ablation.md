# Multimodal Retrieval Ablation — Table 3 (`--mode full`)

- **Git Commit:** `fba2199` (dirty=True)
- **Corpus A SHA:** `6261b96ff1f2d631` | **Runtime:** `Tesla-T4-15GB` | **Pages:** `2545`
- **Timestamp UTC:** `2026-12-14T09:28:57.438333Z`

| Pipeline | Recall@5 (Simple) | Recall@5 (Nested/Scan) | Recall@10 | MRR@10 | Avg Query Latency (ms) | Index Container RAM (MB) | Peak GPU VRAM (GiB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Pipeline A: `Docling` (Table-Aware) + `BGE-M3` | 0.2250 | 0.2000 | 0.2687 | 0.1348 | 6.97 | 198.6 | 2.44 |
| Pipeline B: `vidore/colqwen2-v1.0` + `MaxSim` (Binary) | 0.4750 | 0.3625 | 0.4813 | 0.3260 | 603.96 | 633.8 | 4.55 |
