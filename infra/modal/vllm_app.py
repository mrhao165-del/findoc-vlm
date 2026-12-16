"""Modal 1.x scale-to-zero L4 GPU vLLM serving endpoint for FinDoc-VLM Public Live Demo.

Deploy (Track 5C, requires `findoc-demo-secrets` Modal Secret containing `VLLM_API_KEY`):
    modal deploy infra/modal/vllm_app.py

Security & Parity Locks:
  - Enforces `--api-key` from `VLLM_API_KEY` secret (fails fast if missing or `"not-needed"`)
    so external callers cannot hit the GPU directly bypassing the rate-limited Gateway.
  - Locks pixel parity (`min_pixels=200704`, `max_pixels=1003520`, `image=1`).
  - Uses `--enforce-eager` ONLY on serverless scale-to-zero Modal L4 to shorten cold start
    after idle scaledown (production K8s `values-gpu.yaml` retains CUDA graphs).
"""

from __future__ import annotations

import json
import os
import subprocess

import modal

APP_NAME = "findoc-vlm-vllm"
MODEL_ID = "Heikapu/findoc-qwen2.5-vl-7b-sft-dpo-awq"
VLLM_PORT = 8000
VLM_MIN_PIXELS = 200_704
VLM_MAX_PIXELS = 1_003_520

app = modal.App(APP_NAME)

hf_cache_volume = modal.Volume.from_name("findoc-hf-cache", create_if_missing=True)

vllm_image = (
    modal.Image.from_registry("vllm/vllm-openai:v0.8.5.post1", add_python=None)
    .entrypoint([])
    .env(
        {
            "HF_HOME": "/root/.cache/huggingface",
            "HF_HUB_ENABLE_HF_TRANSFER": "1",
            "IMAGE_DPI": "150",
            "VLM_MIN_PIXELS": str(VLM_MIN_PIXELS),
            "VLM_MAX_PIXELS": str(VLM_MAX_PIXELS),
        }
    )
)


def build_vllm_serve_command(*, api_key: str, model_id: str = MODEL_ID) -> list[str]:
    """Build vLLM CLI args with API key protection, pixel parity, and eager cold-start."""
    clean_key = api_key.strip()
    if not clean_key or clean_key.lower() == "not-needed":
        raise RuntimeError(
            "VLLM_API_KEY must be set to a strong non-default secret in Modal Secret "
            "'findoc-demo-secrets' to prevent unauthorized direct calls to the L4 GPU endpoint."
        )
    mm_kwargs = json.dumps({"min_pixels": VLM_MIN_PIXELS, "max_pixels": VLM_MAX_PIXELS})
    mm_limit = json.dumps({"image": 1})
    return [
        "vllm",
        "serve",
        model_id,
        "--host",
        "0.0.0.0",
        "--port",
        str(VLLM_PORT),
        "--api-key",
        clean_key,
        "--dtype",
        "bfloat16",
        "--max-model-len",
        "8192",
        "--max-num-seqs",
        "32",
        "--gpu-memory-utilization",
        "0.90",
        "--enforce-eager",
        "--mm-processor-kwargs",
        mm_kwargs,
        "--limit-mm-per-prompt",
        mm_limit,
    ]


@app.function(
    image=vllm_image,
    gpu="L4",
    secrets=[modal.Secret.from_name("findoc-demo-secrets")],
    volumes={"/root/.cache/huggingface": hf_cache_volume},
    scaledown_window=120,
    max_containers=1,
    timeout=600,
)
@modal.concurrent(max_inputs=32)
@modal.web_server(port=VLLM_PORT, startup_timeout=600)
def serve() -> None:
    """Launch OpenAI-compatible vLLM server on Modal L4 with scale-to-zero cost protection."""
    api_key = os.environ.get("VLLM_API_KEY", "")
    model_id = os.environ.get("VLLM_MODEL_NAME", MODEL_ID).strip() or MODEL_ID
    cmd = build_vllm_serve_command(api_key=api_key, model_id=model_id)
    subprocess.Popen(cmd)
