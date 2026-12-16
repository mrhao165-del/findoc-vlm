# FinDoc-VLM Native Web UI (`src/gateway/ui/`)

The redesigned **FinDoc-VLM** web interface (HTML5 + Institutional Slate & Teal CSS Design System + Vanilla ES6 JS, optimized for Vietnamese typography `Be Vietnam Pro` + `JetBrains Mono` `tabular-nums`) is **served directly by the FastAPI Gateway** at `/` and `/ui`:

- **Local Docker Compose / `kind`:** `http://127.0.0.1:8080/` (Swagger API remains at `/docs`)
- **Modal 24/7 Public Live Demo:** `https://<modal-gateway-url>/` (single HTTPS URL, zero extra RAM, zero CORS friction)

## Optional Standalone Launch (Separate Port `:7860`)

```bash
MODAL_GATEWAY_URL=http://127.0.0.1:8080 .venv/Scripts/python.exe demo_ui/app.py
```
