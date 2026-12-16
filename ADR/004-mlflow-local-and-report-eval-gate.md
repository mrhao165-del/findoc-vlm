# ADR-004: Local MLflow Store & Committed Provenance Reports for Automated CI/CD Eval Gate

- **Status:** Accepted
- **Date:** 2026-12-16
- **Deciders:** FinDoc-VLM Maintainer & AI Engineering Team
- **Supersedes / Clarifies:** DagsHub MLflow requirement in `docs/00-master-architecture.md`, `docs/03-infra-topology.md`, and `docs/phases/phase-5-mlops-k8s.md`.

---

## 1. Context

During Phase 1–4 execution, the original specification assumed **DagsHub** free-tier hosted MLflow (`https://dagshub.com/<username>/findoc-vlm.mlflow`) would serve as the remote experiment tracking and model registry server for the Phase 5 GitHub Actions Automated Eval Gate (`src/eval/mlflow_gate.py`).

However, when attempting to register a DagsHub account for this project, DagsHub displayed:

> *"Registration is closed — New accounts cannot be created at this time."*

Additionally:
1. Local `./mlruns/` is intentionally gitignored (`.gitignore`) so transient smoke experiments and binary artifacts do not bloat the Git repository.
2. All official Phase 1–4 full benchmarks (`reports/full/phase1_baseline_gemini.json`, `phase2_ablation.json`, `phase2_qdrant_scale.json`, `phase3_table1_extraction.json`, `phase3_table2_vllm_serving.json`, `phase4_loadtest.json`) are already tracked in Git with cryptographic `dvc_data_hash`, `git_commit`, `mode="full"`, `gpu_type`, `image_dpi=150`, `vlm_min_pixels=200704`, and `vlm_max_pixels=1003520` provenance blocks.
3. GitHub Actions CI must execute deterministically on every Push and Pull Request without external SaaS registration blocks or paid MLflow hosting.

---

## 2. Decision

We adopt a **Dual-Source, Zero-Mock MLflow Eval Gate** architecture in `src/eval/mlflow_gate.py` backed by explicit, version-controlled thresholds in `configs/eval_gate_thresholds.yaml`:

1. **Local / Pluggable MLflow Tracking & Model Registry (`--source mlflow` + `--sync-from-reports`):**
   - Default `MLFLOW_TRACKING_URI` points to `file:./mlruns` (local MLflow 2.x tracking store & model registry). If a remote MLflow server (self-hosted or future managed registry) is configured via `MLFLOW_TRACKING_URI`, `mlflow_gate.py` works unchanged.
   - `python -m src.eval.mlflow_gate --sync-from-reports` deterministically ingests the verified `reports/full/*.json` artifacts for the locked flagship variant (`Heikapu/findoc-qwen2.5-vl-7b-sft-dpo-awq`) into MLflow, logs all provenance params/tags and evaluation metrics, and registers a candidate version aliased `@Staging`.
   - `python -m src.eval.mlflow_gate --source mlflow` evaluates the `@Staging` candidate run against `configs/eval_gate_thresholds.yaml` and — only when every provenance lock and quality/latency threshold passes (and `--dry-run` is not set) — promotes the model alias to `@Production` via `MlflowClient.set_registered_model_alias`.
2. **Deterministic GitHub Actions CI Report Mode (`--source reports`):**
   - `.github/workflows/infra-and-eval-gate.yml` runs `python -m src.eval.mlflow_gate --source reports --thresholds configs/eval_gate_thresholds.yaml --dry-run` directly against the committed `reports/full/*.json` artifacts on every push/PR.
   - Both `--source mlflow` and `--source reports` share the **exact same strict validation engine**:
     - Strictly requires `provenance.mode == "full"` (any `"smoke"` run exits non-zero).
     - Strictly requires exact flagship variant match (`target_model_variant: "Heikapu/findoc-qwen2.5-vl-7b-sft-dpo-awq"`).
     - Strictly rejects `None`, non-numeric, `NaN`, or `Inf` metrics (`math.isfinite` guard).
     - Verifies locked `dvc_data_hash`, `image_dpi=150`, `vlm_min_pixels=200704`, `vlm_max_pixels=1003520`, and every metric threshold in `configs/eval_gate_thresholds.yaml`.
3. **Transparent Accounting Verified Rate Floor (`min_accounting_verified_rate: 0.45`):**
   - On the held-out 210-page test split (`e103ec7e4d4460ee`), only `13` pages contain complete balance-sheet grand-total pairs (`applicable_count=13`). The flagship `Heikapu/findoc-qwen2.5-vl-7b-sft-dpo-awq` achieves `46.2% (6/13)` offline (up from Base 3B `30.8%`), while online production requests are protected by Phase 4's deterministic Python `verify_accounting()` + `gemini-3.5-flash-lite` fallback (`100% = 13/13` verified).
   - Setting `min_accounting_verified_rate: 0.45` is honest, non-trivial (blocks Base 3B regression), and prevents silent threshold gaming.

---

## 3. Consequences

- **Positive:**
  - Automated CI/CD Eval Gate runs 100% reliably on GitHub Actions with `$0` cost and zero blocked third-party signups.
  - Full MLflow Model Registry promotion lifecycle (`@Staging` -> `@Production`) is exercised and unit-tested locally against real MLflow 2.22+ APIs.
  - Zero code changes are required if the team later attaches a self-hosted MLflow server via `MLFLOW_TRACKING_URI`.
- **Trade-offs:**
  - Developers running local promotion (`--source mlflow`) first run `--sync-from-reports` after pulling new Colab Pro `reports/full/*.json` files into Git.
