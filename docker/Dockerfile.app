# Multi-stage zero-PyTorch Python 3.11 image for FinDoc-VLM FastAPI AI Gateway (:8080)
# Uses Xenova/bge-m3 ONNX INT8 (~902 MB RSS) -> MUST run with `--workers 1` inside mem_limit=1536m.

FROM python:3.11-slim-bookworm AS builder

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_NO_CACHE=1

RUN pip install --no-cache-dir uv==0.5.24

WORKDIR /build
COPY envs/app/pyproject.toml /build/pyproject.toml

RUN uv venv /opt/venv \
    && uv pip install --python /opt/venv/bin/python -r /build/pyproject.toml


FROM python:3.11-slim-bookworm AS runtime

ARG GIT_COMMIT=unknown

ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/app \
    HF_HOME=/app/cache/hf_home \
    HF_HUB_CACHE=/app/cache/hf_home/hub \
    GATEWAY_PORT=8080 \
    GIT_COMMIT=${GIT_COMMIT}

RUN groupadd --gid 1000 findoc \
    && useradd --uid 1000 --gid 1000 --create-home --shell /bin/bash findoc

WORKDIR /app
COPY --from=builder /opt/venv /opt/venv
COPY configs /app/configs
COPY src /app/src

RUN mkdir -p /app/data /app/cache /app/reports \
    && chown -R findoc:findoc /app

USER findoc
EXPOSE 8080

HEALTHCHECK --interval=15s --timeout=5s --start-period=45s --retries=5 \
    CMD python -c "import urllib.request; r = urllib.request.urlopen('http://127.0.0.1:8080/health', timeout=3); assert r.status == 200"

CMD ["uvicorn", "src.gateway.main:app", "--host", "0.0.0.0", "--port", "8080", "--workers", "1"]
