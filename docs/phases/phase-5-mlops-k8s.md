# Phase 5: Kubernetes/Helm, Modal Live Demo, Scope-Locked Terraform & CI/CD Eval Gate

## 1. Objective
Package `FinDoc-VLM` for production-grade deployment, 24/7 public demo availability, and automated MLOps governance: production Dockerfiles, a complete **Helm chart** verified live on local **`kind` Kubernetes** (CPU stack) + CI-validated NVIDIA GPU manifests (`kubeconform`/`helm lint`), a **24/7 Free-Tier Public Live Demo** (**Modal CPU Gateway + Modal L4 scale-to-zero vLLM + Qdrant Cloud 1 GB + Redis Cloud 30 MB RediSearch + optional lightweight UI**), **scope-locked Terraform IaC** (artifact storage bucket only — zero paid GKE GPU clusters), and a **GitHub Actions Automated Eval Gate** that promotes candidate models in **DagsHub MLflow** from `Staging` to `Production` only when locked quality gates pass.

## 2. Scope Boundary
- **IN SCOPE:**
  - Production Dockerfiles: `docker/Dockerfile.app`, `docker/Dockerfile.docling`, `docker/Dockerfile.vllm` (based on pinned `vllm/vllm-openai` image)
  - Helm Chart (`infra/helm/findoc-vlm/`): Deployments/StatefulSets for `gateway` (with HPA + probes), `celery-worker`, `redis-stack`, `qdrant` (`on_disk_payload=True`), and toggleable `vllm-gpu` (`values-gpu.yaml` with `nvidia.com/gpu: "1"`, startup/readiness probes, `--mm-processor-kwargs`)
  - Local `kind` verification script (`infra/k8s/verify_kind.ps1`) — strictly requires Docker Compose stopped first!
  - **24/7 Free-Tier Public Live Demo:**
    - `infra/modal/vllm_app.py`: Modal L4 scale-to-zero vLLM (`scaledown_window=120`, `max_containers=1`)
    - `infra/modal/gateway_app.py`: Modal CPU ASGI FastAPI Gateway (public HTTPS URL + Swagger `/docs`, `DEMO_MODE=true` rate limiting `10 req/min`, `/v1/ingest` locked behind `X-Demo-Admin-Key`)
    - `scripts/seed_demo_cloud.py`: seeds 300–500 curated VN30 pages into **Qdrant Cloud (1 GB Free Tier)** and initializes **Redis Cloud (30 MB Free Tier, RediSearch enabled — NOT Upstash)**
    - Optional lightweight UI (`demo_ui/` — Gradio/Streamlit on Hugging Face Spaces or Next.js on Vercel) calling Modal Gateway HTTPS URL
  - Scope-locked Terraform (`infra/terraform/`): Cloudflare R2 / S3 artifact bucket for DVC + MLflow artifacts + least-privilege IAM policy, validated in CI (`terraform fmt -check`, `terraform validate`, `tflint`, `terraform plan`)
  - Automated CI/CD Eval Gate (`.github/workflows/infra-and-eval-gate.yml` + `src/eval/mlflow_gate.py`): per **`ADR/004-mlflow-local-and-report-eval-gate.md`** (DagsHub closed new signups), validates flagship candidate metrics from local/remote MLflow (`--source mlflow`) and committed `reports/full/*.json` (`--source reports` in GitHub Actions) against `configs/eval_gate_thresholds.yaml` before promoting the `@Production` alias
  - Final CV & README Benchmark Summary aggregation (`reports/full/FINAL_BENCHMARK_SUMMARY.md`)
- **OUT OF SCOPE:**
  - DO NOT provision a live paid GKE / EKS / AKS GPU cluster via Terraform
  - DO NOT modify core model weights, schemas, or evaluation metric formulas (Phases 0–4)
  - DO NOT run `docker compose` simultaneously with `kind` on the 16 GB laptop

## 3. Contracts & Dependencies
- Strictly obey `docs/03-infra-topology.md#4-phase-5-cloud--terraform-scope-lock-cost-safety` and `AGENTS.md` (stop Docker Compose before starting `kind`).
- Ensure `vllm-gpu` Helm template and `infra/modal/vllm_app.py` enforce identical `--mm-processor-kwargs '{"min_pixels": 200704, "max_pixels": 1003520}'` from `docs/01-contracts.md#constants`.
- Eval Gate promotion thresholds MUST be explicit, version-controlled in `configs/eval_gate_thresholds.yaml`, and non-zero.

## 4. Files to Create / Modify
- `docker/Dockerfile.app` (Create — multi-stage non-root Python 3.11 image for FastAPI Gateway `:8080` + `BGE-M3` ONNX INT8 query encoder, built from `envs/app/`)
- `docker/Dockerfile.docling` (Create — isolated OCR ingestion & `celery-worker` image built from `envs/docling/` with `Docling`/`PaddleOCR` + `BGE-M3` + `Celery`)
- `docker/Dockerfile.vllm` (Create — pinned `vllm/vllm-openai` production serving image)
- `infra/helm/findoc-vlm/Chart.yaml` (Create)
- `infra/helm/findoc-vlm/values.yaml` (Create — default 16GB-safe CPU values for `kind` with explicit resource requests/limits)
- `infra/helm/findoc-vlm/values-gpu.yaml` (Create — production GPU overlay enabling `vllm-gpu` pod with `nvidia.com/gpu: "1"`)
- `infra/helm/findoc-vlm/templates/` (Create — `gateway-deployment.yaml`, `gateway-hpa.yaml`, `worker-deployment.yaml`, `qdrant-statefulset.yaml`, `redis-deployment.yaml`, `vllm-deployment.yaml`, `services.yaml`, `configmap.yaml`)
- `infra/k8s/kind-config.yaml` (Create — single-node lightweight `kind` config)
- `infra/k8s/verify_kind.ps1` (Create — verifies Docker Compose is stopped, creates `kind` cluster, installs Helm chart, waits for pods Ready, curls `/health`)
- `infra/modal/vllm_app.py` (Create — scale-to-zero Modal L4 vLLM endpoint, `scaledown_window=120`, `max_containers=1`)
- `infra/modal/gateway_app.py` (Create — Modal CPU ASGI FastAPI Gateway mounting `src/gateway/main.py` with `DEMO_MODE=true` IP rate limit & `X-Demo-Admin-Key` guard)
- `scripts/seed_demo_cloud.py` (Create — seeds 300–500 curated VN30 pages to Qdrant Cloud 1 GB Free Tier & validates Redis Cloud RediSearch `FT._LIST`)
- `demo_ui/` (Optional Create — minimal Vercel Next.js or Hugging Face Spaces Gradio/Streamlit UI calling Modal Gateway HTTPS endpoint)
- `infra/terraform/main.tf`, `variables.tf`, `outputs.tf`, `versions.tf`, `terraform.tfvars.example` (Create — scope-locked artifact storage bucket + lifecycle policy)
- `configs/eval_gate_thresholds.yaml` (Create — minimum Field F1, TEDS, Accounting Verified Rate, Unconstrained JSON Validity, and max p95 TTFT thresholds)
- `src/eval/mlflow_gate.py` (Create — queries DagsHub MLflow candidate run, verifies thresholds + provenance `mode == "full"`, exits non-zero on failure, promotes alias on pass)
- `.github/workflows/infra-and-eval-gate.yml` (Create — runs `helm lint`, `helm template | kubeconform` on BOTH `values.yaml` and `values-gpu.yaml`, `terraform fmt -check`, `terraform validate`, `tflint`, and `mlflow_gate.py`)
- `tests/test_mlflow_gate.py` (Create — verifies gate blocks promotion on `mode == "smoke"` or below-threshold metrics and passes on valid `mode == "full"` run)

## 5. Implementation Steps
1. Author production Dockerfiles (`docker/Dockerfile.app`, `Dockerfile.docling`, `Dockerfile.vllm`) and verify local image build for `Dockerfile.app`.
2. Author Helm chart (`infra/helm/findoc-vlm/`) with strict resource requests/limits, readiness/liveness/startup probes, HPA, and `values-gpu.yaml`. Validate manifests with `helm lint` and `kubeconform`.
3. Stop all Docker Compose containers (`docker compose down`), run `infra/k8s/verify_kind.ps1` on local `kind` cluster, verify all CPU pods reach `Running`/`Ready` and `/health` responds `200 OK`, then tear down `kind` cleanly (`kind delete cluster`) to free RAM.
4. **Deploy 24/7 Free-Tier Public Live Demo:**
   - Provision **Qdrant Cloud (1 GB Free Tier)** and **Redis Cloud (30 MB Free Tier with RediSearch module enabled)**; run `python scripts/seed_demo_cloud.py --limit 300` to populate curated VN30 demo pages.
   - Deploy `modal deploy infra/modal/vllm_app.py` (`max_containers=1`, `scaledown_window=120`) and `modal deploy infra/modal/gateway_app.py` (`DEMO_MODE=true`, `DEMO_RATE_LIMIT_RPM=10`, `/v1/ingest` protected by `X-Demo-Admin-Key`).
   - *(Optional)* Deploy lightweight `demo_ui/` on Vercel or Hugging Face Spaces pointing to the Modal Gateway HTTPS URL (or expose Modal Gateway Swagger `/docs` directly as the live API demo).
5. Author scope-locked `infra/terraform/` (artifact storage bucket only) and validate with `terraform fmt -check` and `terraform validate`.
6. Implement `configs/eval_gate_thresholds.yaml`, `src/eval/mlflow_gate.py` (explicitly rejecting `mode="smoke"` runs!), unit tests `tests/test_mlflow_gate.py`, and `.github/workflows/infra-and-eval-gate.yml`.
7. Aggregate verified `reports/full/*.md` tables (Tables 1, 2, 3, 4A, 4B) into `reports/full/FINAL_BENCHMARK_SUMMARY.md` ready for `README.md` and CV bullet updates.

## 6. Verification Gate
The Agent MUST run and paste verbatim outputs:
- `pytest tests/test_mlflow_gate.py -v` (100% pass, including rejection of `mode="smoke"` runs from promotion)
- `helm lint infra/helm/findoc-vlm` (0 errors)
- `helm template findoc infra/helm/findoc-vlm -f infra/helm/findoc-vlm/values-gpu.yaml | kubeconform -strict -summary` (100% valid K8s manifests including GPU pod & HPA)
- `terraform -chdir=infra/terraform fmt -check` and `terraform -chdir=infra/terraform validate` (0 errors)
- Local `kind` verification (with Docker Compose stopped): `kubectl get pods` shows `gateway`, `celery-worker`, `qdrant`, `redis-stack` all `1/1 Running`, `kubectl get hpa` shows gateway HPA active, and port-forwarded `curl.exe -fsS http://localhost:8080/health` returns `200 OK`
- Public Live Demo verification (Modal + Qdrant Cloud + Redis Cloud):
  - `curl.exe -fsS https://<modal-gateway-url>/health` returns `200 OK` (`qdrant: "up"`, `redis: "up"`, `vllm_configured: true`)
  - Send identical VN30 query twice to `POST https://<modal-gateway-url>/v1/query`: 1st request returns `cache_hit: false` (real Modal vLLM response + Langfuse trace), 2nd request returns `cache_hit: true` (`< 150ms`) from Redis Cloud RediSearch
  - Unauthenticated `POST https://<modal-gateway-url>/v1/ingest` returns `401/403` when `DEMO_MODE=true`
- `python -m src.eval.mlflow_gate --source mlflow --dry-run` (against local `./mlruns` synced via `--sync-from-reports`, or configured `MLFLOW_TRACKING_URI`) and `python -m src.eval.mlflow_gate --source reports --dry-run` verify the real Phase 3/4 flagship candidate against `configs/eval_gate_thresholds.yaml` (see `ADR/004`).

## 7. Failure & Escalation Policy
- If `kind`, `helm`, `kubeconform`, or `terraform` CLIs are not installed locally on Windows: do NOT skip validation; report the exact missing CLI binary name and provide exact `winget` / `choco` install commands (and ensure GitHub Actions workflow runs all four tools automatically on PRs).
- If `mlflow_gate.py` rejects the candidate model because a real metric fell below threshold: NEVER lower thresholds silently to force a green CI build; report the exact failing metric and open an ADR or iterate on Phase 3 training/data.
