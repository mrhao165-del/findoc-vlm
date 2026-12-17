"""Modal 1.x CPU ASGI FastAPI Gateway for FinDoc-VLM 24/7 Free-Tier Public Live Demo.

Deploy (Track 5C, after `infra/modal/vllm_app.py` and `scripts/seed_demo_cloud.py`):
    modal deploy infra/modal/gateway_app.py

Key Demo Guardrails:
  - Enforces `DEMO_MODE=true`, `DEMO_RATE_LIMIT_RPM=10`, and `X-Demo-Admin-Key` on `/v1/ingest`.
  - Pre-bakes `Xenova/bge-m3` ONNX INT8 into the Modal image so Gateway cold start stays < 5s.
  - Sets `VLLM_TIMEOUT_SECONDS=120` to tolerate Modal L4 scale-to-zero cold start (~45-90s).
  - Maps `CELERY_BROKER_URL` to `REDIS_URL` (single `DB 0`) for Redis Cloud 30 MB Free Tier parity.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import modal

APP_NAME = "findoc-vlm-gateway"
_HERE = Path(__file__).resolve()
REPO_ROOT = _HERE.parents[2] if len(_HERE.parents) > 2 else _HERE.parent
HF_BAKED_CACHE = "/opt/hf_cache"

app = modal.App(APP_NAME)


def _preload_bge_m3_onnx() -> None:
    """Bake exact Xenova/bge-m3 ONNX INT8 files used by BgeM3OnnxEncoder for sub-5s cold starts."""
    from huggingface_hub import hf_hub_download

    repo_id = "Xenova/bge-m3"
    for filename in ("onnx/model_quantized.onnx", "tokenizer.json"):
        hf_hub_download(repo_id=repo_id, filename=filename)


gateway_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "fastapi>=0.115.0,<1.0.0",
        "uvicorn[standard]>=0.32.0,<1.0.0",
        "pydantic>=2.9.0,<3.0.0",
        "pydantic-settings>=2.6.0,<3.0.0",
        "httpx>=0.27.0,<1.0.0",
        "numpy>=1.26.0,<3.0.0",
        "pillow>=10.4.0,<12.0.0",
        "pypdfium2>=4.30.0,<5.0.0",
        "pyyaml>=6.0.2,<7.0.0",
        "qdrant-client>=1.13.0,<2.0.0",
        "redis>=5.2.0,<6.0.0",
        "celery[redis]>=5.4.0,<6.0.0",
        "onnxruntime>=1.19.0,<2.0.0",
        "tokenizers>=0.20.0,<1.0.0",
        "huggingface_hub>=0.26.0,<1.0.0",
        "langfuse>=2.50.0,<4.0.0",
        "google-genai>=1.0.0,<2.0.0",
        "python-dotenv>=1.0.0,<2.0.0",
    )
    .env(
        {
            "PYTHONPATH": "/app",
            "HF_HOME": HF_BAKED_CACHE,
            "HF_HUB_CACHE": f"{HF_BAKED_CACHE}/hub",
            "DEMO_MODE": "true",
            "DEMO_RATE_LIMIT_RPM": "10",
            "VLLM_TIMEOUT_SECONDS": "120",
            "VLLM_MAX_TOKENS": "2048",
            "PRELOAD_ENCODER": "true",
            "GATEWAY_API_CACHE_DB": "/tmp/gateway_api_responses.sqlite",
            "VLLM_MODEL_NAME": "Heikapu/findoc-qwen2.5-vl-7b-sft-dpo-awq",
        }
    )
    .run_function(_preload_bge_m3_onnx)
)
if (REPO_ROOT / "src").is_dir():
    gateway_image = gateway_image.add_local_dir(str(REPO_ROOT / "src"), remote_path="/app/src")
if (REPO_ROOT / "configs").is_dir():
    gateway_image = gateway_image.add_local_dir(
        str(REPO_ROOT / "configs"), remote_path="/app/configs"
    )


def configure_demo_environment() -> None:
    """Enforce mandatory demo-mode invariants and Redis Cloud single-DB (DB 0) compatibility."""
    os.environ["DEMO_MODE"] = "true"
    os.environ.setdefault("DEMO_RATE_LIMIT_RPM", "10")
    os.environ.setdefault("VLLM_TIMEOUT_SECONDS", "120")
    os.environ.setdefault("PRELOAD_ENCODER", "true")
    os.environ.setdefault("GATEWAY_API_CACHE_DB", "/tmp/gateway_api_responses.sqlite")

    # Accept cloud-prefixed secret aliases seamlessly so Track 5C secrets never drift
    if not os.environ.get("QDRANT_URL", "").strip() and os.environ.get(
        "QDRANT_CLOUD_URL", ""
    ).strip():
        os.environ["QDRANT_URL"] = os.environ["QDRANT_CLOUD_URL"].strip()
    if (
        not os.environ.get("QDRANT_API_KEY", "").strip()
        and os.environ.get("QDRANT_CLOUD_API_KEY", "").strip()
    ):
        os.environ["QDRANT_API_KEY"] = os.environ["QDRANT_CLOUD_API_KEY"].strip()
    if not os.environ.get("REDIS_URL", "").strip() and os.environ.get(
        "REDIS_CLOUD_URL", ""
    ).strip():
        os.environ["REDIS_URL"] = os.environ["REDIS_CLOUD_URL"].strip()

    # Redis Cloud 30 MB Free Tier exposes ONLY DB 0 (`SELECT 1` fails).
    # Semantic cache uses `findoc:semcache:*` while JobStateStore uses `findoc:job:*`.
    redis_url = os.environ.get("REDIS_URL", "").strip()
    if redis_url and not os.environ.get("CELERY_BROKER_URL", "").strip():
        os.environ["CELERY_BROKER_URL"] = redis_url

    if not os.environ.get("DEMO_ADMIN_KEY", "").strip():
        raise RuntimeError(
            "DEMO_ADMIN_KEY must be configured in Modal Secret 'findoc-demo-secrets' "
            "when deploying in DEMO_MODE=true."
        )


@app.function(
    image=gateway_image,
    cpu=2.0,
    memory=3072,
    secrets=[modal.Secret.from_name("findoc-demo-secrets")],
    scaledown_window=300,
    max_containers=2,
    timeout=180,
)
@modal.concurrent(max_inputs=50)
@modal.asgi_app()
def fastapi_app() -> Any:
    """Expose FinDoc-VLM FastAPI Gateway (/health, /docs, /v1/query) on Modal HTTPS."""
    if "/app" not in sys.path:
        sys.path.insert(0, "/app")
    configure_demo_environment()
    from src.gateway.main import create_app

    return create_app()
