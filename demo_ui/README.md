---
title: FinDoc-VLM Live Demo
emoji: 📊
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 5.9.1
app_file: app.py
pinned: false
---

# FinDoc-VLM Public Live Demo UI

Lightweight Gradio frontend for the **FinDoc-VLM** 24/7 Free-Tier Public Live Demo.

## Configuration

Set Space environment variable `MODAL_GATEWAY_URL` to your deployed Modal CPU FastAPI Gateway HTTPS URL (from `modal deploy infra/modal/gateway_app.py`), e.g.:

```text
MODAL_GATEWAY_URL=https://<workspace>--findoc-vlm-gateway-fastapi-app.modal.run
```

## Local Run

```bash
pip install -r demo_ui/requirements.txt
MODAL_GATEWAY_URL=http://127.0.0.1:8080 python demo_ui/app.py
```
