"""Standalone launcher for the FinDoc-VLM Native Web UI (synced with `src/gateway/ui/`).

In standard local Docker Compose, `kind` Kubernetes, and Modal 24/7 Live Demo deployments,
the FastAPI Gateway (`src/gateway/main.py`) serves this exact UI directly at `/` and `/ui`
so users only need a single HTTPS URL (`http://127.0.0.1:8080/` or Modal Gateway URL).

Use this standalone launcher ONLY if you want to host the frontend on a separate port/origin
(for example, Hugging Face Spaces Docker/Python Space pointing to `MODAL_GATEWAY_URL`).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import uvicorn
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

REPO_ROOT = Path(__file__).resolve().parents[1]
UI_DIR = REPO_ROOT / "src" / "gateway" / "ui"
DEFAULT_GATEWAY_URL = os.environ.get("MODAL_GATEWAY_URL", "http://127.0.0.1:8080").rstrip("/")
HTTP_TIMEOUT_SECONDS = 160.0
SAMPLE_TICKERS = ("VNM", "HPG", "VND")


def create_standalone_ui_app(gateway_url: str = DEFAULT_GATEWAY_URL) -> FastAPI:
    """Serve the synced native web UI with optional pre-populated external Gateway URL."""
    ui_app = FastAPI(title="FinDoc-VLM Standalone Web UI", version="0.5.0")
    ui_app.mount("/ui", StaticFiles(directory=str(UI_DIR)), name="ui")

    @ui_app.get("/", response_class=HTMLResponse, include_in_schema=False)
    async def index() -> HTMLResponse:
        html = (UI_DIR / "index.html").read_text(encoding="utf-8")
        if gateway_url:
            safe_url = json.dumps(gateway_url)
            bootstrap = f"<script>window.__FINDOC_GATEWAY_URL__ = {safe_url};</script>"
            html = html.replace("</head>", f"  {bootstrap}\n</head>", 1)
        return HTMLResponse(content=html)

    return ui_app


app = create_standalone_ui_app()


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "7860")))
