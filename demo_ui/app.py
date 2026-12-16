"""Lightweight Gradio UI for FinDoc-VLM 24/7 Public Live Demo (Hugging Face Spaces ready).

Points directly to the Modal CPU FastAPI Gateway (`MODAL_GATEWAY_URL`) which fronts:
  - Qdrant Cloud (1 GB Free Tier, 300 curated VN30 pages, Scalar INT8)
  - Redis Cloud (30 MB Free Tier, RediSearch Pre-filtered Semantic Cache)
  - Modal L4 Scale-to-Zero vLLM (`Heikapu/findoc-qwen2.5-vl-7b-sft-dpo-awq`)
  - Langfuse Cloud v3 Observability
"""

from __future__ import annotations

import os
from collections.abc import Callable
from typing import Any

import gradio as gr
import httpx

DEFAULT_GATEWAY_URL = os.environ.get("MODAL_GATEWAY_URL", "http://127.0.0.1:8080").rstrip("/")
# >= 150s timeout to absorb Modal L4 scale-to-zero cold start (~45-90s on first call after idle)
HTTP_TIMEOUT_SECONDS = 160.0

SAMPLE_QUERIES: list[tuple[str, str, bool, bool]] = [
    (
        "VNM — Vinamilk (Cacheable)",
        "Tổng tài sản và doanh thu thuần của Vinamilk (VNM) năm 2024 là bao nhiêu?",
        True,
        True,
    ),
    (
        "HPG — Hòa Phát (Cache Isolation vs VNM)",
        "Tổng tài sản và lợi nhuận sau thuế của Hòa Phát (HPG) năm 2024 là bao nhiêu?",
        True,
        True,
    ),
    (
        "Bẫy đơn vị VND (QueryNormalizer Guard)",
        "Doanh thu của Vinamilk năm 2024 tính theo tỷ VND là bao nhiêu?",
        True,
        False,
    ),
    (
        "So sánh 2 mã (Auto Cache Bypass)",
        "So sánh doanh thu thuần và tổng tài sản của VNM và HPG năm 2024",
        True,
        False,
    ),
]


def format_accounting_badge(accounting_check: dict[str, Any] | None) -> str:
    """Format deterministic Python accounting verification badge."""
    if not accounting_check:
        return "ℹ️ Freeform Q&A (Structured accounting check not requested)"
    status = str(accounting_check.get("status", "unknown")).lower()
    err = accounting_check.get("max_relative_error")
    err_txt = f" (max rel error: {float(err) * 100:.3f}%)" if err is not None else ""
    if status == "verified":
        return f"✅ VERIFIED — Accounting identities balanced{err_txt}"
    if status == "mismatch":
        return f"⚠️ MISMATCH — Accounting imbalance detected{err_txt}"
    return "🟡 NOT_APPLICABLE — Partial/continuation table (no false fallback)"


def format_routing_summary(payload: dict[str, Any]) -> str:
    """Format Cache Hit / Bypass, Model Router, and Latency telemetry summary."""
    routing = payload.get("routing") or {}
    telemetry = payload.get("telemetry") or {}
    cache_hit = bool(routing.get("cache_hit", False))
    cache_bypass = bool(routing.get("cache_bypass", False))
    fallback = bool(routing.get("fallback_triggered", False))
    model = routing.get("model_used", "unknown")

    if cache_hit:
        cache_badge = "⚡ REDIS SEMANTIC CACHE HIT"
    elif cache_bypass:
        cache_badge = "🛡️ CACHE BYPASS (Multi-ticker / Unscoped Safety)"
    else:
        cache_badge = "🔥 CACHE MISS -> LIVE GPU INFERENCE"

    fb_txt = (
        f"Yes ({routing.get('fallback_reason', 'triggered')})" if fallback else "No (vLLM Primary)"
    )
    total_ms = telemetry.get("total_ms", 0.0)
    ret_ms = telemetry.get("retrieval_ms", 0.0)
    vllm_ms = telemetry.get("vllm_inference_ms")
    cost = telemetry.get("cost_usd", 0.0)
    vllm_str = f"{float(vllm_ms):.1f} ms" if vllm_ms is not None else "0.0 ms (cached)"

    return (
        f"**{cache_badge}**  \n"
        f"- **Model:** `{model}` | **Fallback:** `{fb_txt}`  \n"
        f"- **Total Latency:** `{float(total_ms):.1f} ms` "
        f"(Retrieval: `{float(ret_ms):.1f} ms`, vLLM: `{vllm_str}`)  \n"
        f"- **Estimated Cost:** `${float(cost):.6f}` | "
        f"**Request ID:** `{payload.get('request_id', 'n/a')}`"
    )


def format_citations_rows(citations: list[dict[str, Any]]) -> list[list[Any]]:
    rows: list[list[Any]] = []
    for c in citations:
        rows.append(
            [
                c.get("ticker", ""),
                c.get("fiscal_year", ""),
                c.get("page_num", ""),
                round(float(c.get("score", 0.0)), 4),
                c.get("doc_id", ""),
            ]
        )
    return rows


def check_gateway_health(gateway_url: str) -> str:
    url = gateway_url.strip().rstrip("/") + "/health"
    try:
        with httpx.Client(timeout=httpx.Timeout(15.0, connect=10.0)) as client:
            resp = client.get(url)
            resp.raise_for_status()
            data = resp.json()
        return (
            f"🟢 Gateway `{data.get('status')}` | Qdrant: `{data.get('qdrant')}` | "
            f"Redis: `{data.get('redis')}` | vLLM Configured: `{data.get('vllm_configured')}` | "
            f"Commit: `{data.get('git_commit')}`"
        )
    except Exception as exc:  # noqa: BLE001
        return f"🔴 Health check failed ({url}): {exc}"


def run_query(
    gateway_url: str,
    query: str,
    use_cache: bool,
    extract_structured: bool,
    top_k: int,
) -> tuple[str, str, str, dict[str, Any] | None, list[list[Any]]]:
    clean_query = query.strip()
    if not clean_query:
        return "Vui lòng nhập câu hỏi tài chính VN30.", "", "", None, []

    endpoint = gateway_url.strip().rstrip("/") + "/v1/query"
    body = {
        "query": clean_query,
        "pipeline": "ocr",
        "top_k": int(top_k),
        "use_cache": bool(use_cache),
        "extract_structured": bool(extract_structured),
    }
    try:
        with httpx.Client(timeout=httpx.Timeout(HTTP_TIMEOUT_SECONDS, connect=15.0)) as client:
            resp = client.post(endpoint, json=body)
            if resp.status_code == 429:
                return (
                    "⚠️ Demo rate limit (10 req/min) exceeded. Vui lòng chờ vài giây rồi thử lại.",
                    "",
                    "HTTP 429 Rate Limited",
                    None,
                    [],
                )
            resp.raise_for_status()
            data: dict[str, Any] = resp.json()
    except httpx.TimeoutException:
        return (
            "⏱️ Request timed out (>160s). Modal L4 GPU có thể đang cold start — vui lòng gửi lại.",
            "",
            "Timeout (>160s)",
            None,
            [],
        )
    except Exception as exc:  # noqa: BLE001
        return f"❌ Gateway error: {exc}", "", str(exc), None, []

    answer = str(data.get("answer") or "")
    acc_badge = format_accounting_badge(data.get("accounting_check"))
    routing_md = format_routing_summary(data)
    extraction = data.get("extraction")
    citations = format_citations_rows(data.get("citations") or [])
    return answer, acc_badge, routing_md, extraction, citations


def _make_sample_filler(
    q_text: str, q_cache: bool, q_struct: bool
) -> Callable[[], tuple[str, bool, bool]]:
    """Return a zero-arg Gradio 5.x click callback avoiding inspect.signature parameter mismatch."""

    def _fill() -> tuple[str, bool, bool]:
        return q_text, q_cache, q_struct

    return _fill


def build_demo() -> gr.Blocks:
    with gr.Blocks(title="FinDoc-VLM — Vietnamese Financial Document AI Demo") as demo:
        gr.Markdown(
            "# FinDoc-VLM — Multimodal Vietnamese Financial Document Intelligence\n"
            "Powered by fine-tuned **`Qwen2.5-VL-7B (SFT + DPO, AWQ)`** on Modal L4 "
            "(scale-to-zero), **Qdrant Cloud** (Scalar INT8), **Redis Cloud RediSearch** "
            "Semantic Cache, and deterministic VAS accounting verification.\n\n"
            "> **Lưu ý Cold Start (Scale-to-Zero):** Request **đầu tiên** sau khi GPU Modal L4 "
            "ngủ đông có thể mất **~45–90 giây** để khởi động container vLLM. Hãy nhấn gửi lại "
            "cùng câu hỏi (hoặc diễn đạt tương đương) để xem "
            "**Redis Semantic Cache hit < 150ms**!"
        )

        with gr.Row():
            gateway_url_in = gr.Textbox(
                label="FinDoc-VLM Gateway URL",
                value=DEFAULT_GATEWAY_URL,
                scale=4,
            )
            health_btn = gr.Button("Check /health", scale=1)
        health_out = gr.Markdown(value="")

        query_in = gr.Textbox(
            label="Câu hỏi Báo cáo Tài chính (VN30)",
            placeholder=(
                "Ví dụ: Tổng tài sản và doanh thu thuần của Vinamilk (VNM) năm 2024 là bao nhiêu?"
            ),
            lines=2,
        )
        with gr.Row():
            use_cache_in = gr.Checkbox(label="Enable Redis Semantic Cache (0.92)", value=True)
            extract_structured_in = gr.Checkbox(
                label="Extract Strict FinancialExtraction JSON + Accounting Check", value=True
            )
            top_k_in = gr.Slider(label="Top-K Chunks", minimum=1, maximum=8, value=4, step=1)
            submit_btn = gr.Button("Ask FinDoc-VLM", variant="primary")

        gr.Markdown("### Câu hỏi mẫu VN30 (bấm để nạp nhanh)")
        with gr.Row():
            for label, q_text, q_cache, q_struct in SAMPLE_QUERIES:
                btn = gr.Button(label, size="sm")
                btn.click(
                    fn=_make_sample_filler(q_text, q_cache, q_struct),
                    inputs=[],
                    outputs=[query_in, use_cache_in, extract_structured_in],
                )

        routing_out = gr.Markdown(label="Routing & Latency")
        acc_out = gr.Markdown(label="Accounting Verification")
        answer_out = gr.Textbox(label="Answer (Vietnamese)", lines=4)

        with gr.Row():
            extraction_out = gr.JSON(label="Extracted FinancialExtraction JSON")
            citations_out = gr.Dataframe(
                headers=["Ticker", "Fiscal Year", "Page", "Score", "Document ID"],
                label="Retrieved Citations (Qdrant Cloud)",
                interactive=False,
            )

        health_btn.click(fn=check_gateway_health, inputs=[gateway_url_in], outputs=[health_out])
        submit_btn.click(
            fn=run_query,
            inputs=[gateway_url_in, query_in, use_cache_in, extract_structured_in, top_k_in],
            outputs=[answer_out, acc_out, routing_out, extraction_out, citations_out],
        )
    return demo


if __name__ == "__main__":
    build_demo().launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", "7860")))
