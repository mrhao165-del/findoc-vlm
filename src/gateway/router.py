"""Accounting-driven Model Router: vLLM primary + deterministic verifier + Gemini fallback."""

from __future__ import annotations

import asyncio
import base64
import io
import os
import re
import threading
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
from PIL import Image
from pydantic import ValidationError

from src.contracts.accounting_verifier import (
    AccountingCheckResult,
    AccountingCheckStatus,
    verify_accounting,
)
from src.contracts.api import PipelineType
from src.contracts.api_cache import (
    APIBudgetGuard,
    BudgetExceededError,
    IdempotentAPICache,
    compute_bytes_sha256,
    compute_cache_key,
)
from src.contracts.constants import (
    SPAN_FALLBACK_GEMINI,
    SPAN_LLM_VLLM,
    SPAN_VERIFY_ACCOUNTING,
)
from src.contracts.financial import (
    FinancialExtraction,
    schema_sha256,
    to_strict_json_schema,
    vllm_response_format,
)
from src.contracts.provenance import normalize_cross_platform_path
from src.data.image_utils import smart_resize_for_vlm
from src.gateway.config import GatewaySettings
from src.gateway.tracing import QueryTraceContext
from src.vectorstore.qdrant_manager import RetrievalHit

# Reference Gemini API pricing (USD per 1M input/output tokens)
_GEMINI_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gemini-3.5-flash-lite": (0.10, 0.40),
    "gemini-3.5-flash": (0.30, 2.50),
    "gemini-2.5-flash": (0.30, 2.50),
    "gemini-2.5-flash-lite": (0.10, 0.40),
    "gemini-2.5-pro": (1.25, 10.00),
}
# Reference L4 GPU hourly rate for amortized vLLM cost telemetry
_L4_GPU_HOURLY_USD = 0.80
_FENCE_RE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.DOTALL | re.IGNORECASE)
_SCHEMA_HASH = schema_sha256(FinancialExtraction)
_FREEFORM_SCHEMA_HASH = "gateway_freeform_qa_v1"

GeminiCaller = Callable[
    [str, str, bytes | None, bool, int],
    Awaitable[tuple[str, int, int, float]],
]


class UpstreamUnavailableError(RuntimeError):
    """Raised when both primary vLLM and fallback Gemini fail to produce a valid result."""


@dataclass(frozen=True, slots=True)
class RouterResult:
    """Consolidated inference, verification, routing, and telemetry output."""

    answer: str
    extraction: FinancialExtraction | None
    accounting_check: AccountingCheckResult | None
    model_used: str
    fallback_triggered: bool
    fallback_reason: str | None
    vllm_inference_ms: float | None
    tunnel_rtt_ms: float | None
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float


def strip_json_fences(raw_text: str) -> str:
    cleaned = raw_text.strip()
    match = _FENCE_RE.match(cleaned)
    if match:
        return match.group(1).strip()
    return cleaned


def estimate_gemini_cost_usd(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    in_rate, out_rate = _GEMINI_PRICING_PER_1M.get(model, (0.30, 2.50))
    return (max(0, prompt_tokens) / 1_000_000.0) * in_rate + (
        max(0, completion_tokens) / 1_000_000.0
    ) * out_rate


def estimate_vllm_cost_usd(inference_ms: float, *, assumed_concurrency: int = 8) -> float:
    eff_gpu_s = (max(0.0, inference_ms) / 1000.0) / float(max(1, assumed_concurrency))
    return round((eff_gpu_s / 3600.0) * _L4_GPU_HOURLY_USD, 8)


def build_context_block(hits: Sequence[RetrievalHit], *, max_chars: int = 6000) -> str:
    """Format top-k retrieved chunks into a bounded prompt context preserving citations."""
    parts: list[str] = []
    used = 0
    for idx, hit in enumerate(hits, start=1):
        payload = hit.payload
        doc_id = str(payload.get("doc_id") or "unknown_doc")
        ticker = str(payload.get("ticker") or "UNKNOWN")
        year = payload.get("fiscal_year", "N/A")
        page_num = payload.get("page_num", 0)
        text = str(payload.get("text_markdown") or "").strip()
        if not text:
            text = f"[Visual page image: {payload.get('image_uri', 'N/A')}]"
        header = (
            f"[Chunk {idx} | doc_id={doc_id} | ticker={ticker} | "
            f"fiscal_year={year} | page={page_num} | score={hit.score:.4f}]\n"
        )
        remaining = max_chars - used - len(header) - 2
        if remaining <= 80:
            break
        snippet = text[:remaining]
        block = header + snippet
        parts.append(block)
        used += len(block) + 2
    return "\n\n".join(parts)


def build_structured_rag_prompt(
    *,
    query: str,
    context_text: str,
    has_image: bool,
    repair_error: str | None = None,
) -> str:
    """Build concise Vietnamese FinancialExtraction prompt preventing 50-VU JSON truncation."""
    source_desc = (
        "the attached financial page image and retrieved context below"
        if has_image
        else "the retrieved financial statement context below"
    )
    prompt = (
        "You are a Vietnamese financial document extraction engine.\n"
        f"Answer the user question using ONLY observed data from {source_desc}, returning a "
        "SINGLE strict JSON object matching the `FinancialExtraction` schema.\n"
        "Strict rules:\n"
        "1. Extract ONLY the `line_items` directly relevant to the user's question (plus major "
        "grand-total rows if visible) to keep JSON concise, accurate, and complete.\n"
        "2. Preserve exact Vietnamese `label_vi`, VAS `code`, `currency_unit`, and numeric figures "
        "without fabricating numbers.\n"
        "3. Populate `reported_totals` STRICTLY from the `primary_period_label` column when "
        "totals are visible in the context; leave missing totals as `null`.\n"
        "4. Set `is_partial_table=true` if only a subset or continuation of a statement is shown.\n"
        "5. Output ONLY raw JSON (no markdown fences or commentary).\n\n"
        f"User question: {query}\n"
    )
    if context_text:
        prompt += f"\nRetrieved context:\n{context_text}\n"
    if repair_error:
        prompt += (
            "\nPrevious JSON failed Pydantic validation with error:\n"
            f"{repair_error[:500]}\n"
            "Fix every schema violation and return valid strict JSON only.\n"
        )
    return prompt


def build_freeform_rag_prompt(*, query: str, context_text: str, has_image: bool) -> str:
    source_desc = "ảnh trang BCTC đính kèm và ngữ cảnh" if has_image else "ngữ cảnh BCTC dưới đây"
    prompt = (
        f"Bạn là trợ lý phân tích báo cáo tài chính Việt Nam. Dựa hoàn toàn vào {source_desc}, "
        "hãy trả lời ngắn gọn, chính xác bằng tiếng Việt, nêu rõ mã chứng khoán, kỳ báo cáo, "
        "số liệu và đơn vị tiền tệ. Không bịa đặt số liệu nếu không có trong ngữ cảnh.\n\n"
        f"Câu hỏi: {query}\n"
    )
    if context_text:
        prompt += f"\nNgữ cảnh truy xuất:\n{context_text}\n"
    return prompt


_STATEMENT_VI_LABELS: dict[str, str] = {
    "balance_sheet": "Bảng cân đối kế toán",
    "income_statement": "Báo cáo kết quả kinh doanh",
    "cash_flow": "Báo cáo lưu chuyển tiền tệ",
    "invoice": "Hóa đơn tài chính",
    "financial_note": "Thuyết minh BCTC",
    "other": "Báo cáo tài chính",
}
_UNIT_VI_LABELS: dict[str, str] = {
    "VND": "VND",
    "thousand_VND": "nghìn VND",
    "million_VND": "triệu VND",
    "billion_VND": "tỷ VND",
    "USD": "USD",
    "unknown": "theo báo cáo",
}
_ACCOUNTING_VI_LABELS: dict[str, str] = {
    "verified": "đã đối chiếu khớp",
    "mismatch": "cần đối chiếu lại",
    "not_applicable": "trích đoạn báo cáo",
}


def synthesize_answer_from_extraction(
    extraction: FinancialExtraction,
    accounting_check: AccountingCheckResult,
) -> str:
    """Format a concise human-readable Vietnamese summary from validated `FinancialExtraction`."""
    who = extraction.company_ticker or extraction.company_name or "Doanh nghiệp"
    year_txt = f" năm {extraction.fiscal_year}" if extraction.fiscal_year else ""
    stmt_txt = _STATEMENT_VI_LABELS.get(
        extraction.statement_type.value, extraction.statement_type.value
    )
    unit_txt = _UNIT_VI_LABELS.get(extraction.currency_unit.value, extraction.currency_unit.value)
    acc_txt = _ACCOUNTING_VI_LABELS.get(
        accounting_check.status.value, accounting_check.status.value
    )
    header = f"{who}{year_txt} ({stmt_txt}, đơn vị: {unit_txt}, {acc_txt})"

    highlights: list[str] = []
    for item in extraction.line_items[:6]:
        if item.value is None:
            continue
        val_fmt = f"{item.value:,.2f}".rstrip("0").rstrip(".")
        highlights.append(f"{item.label_vi} ({item.period_label}): {val_fmt}")

    if not highlights:
        totals_dict = extraction.reported_totals.model_dump(exclude_none=True)
        for k, v in list(totals_dict.items())[:5]:
            val_fmt = f"{float(v):,.2f}".rstrip("0").rstrip(".")
            highlights.append(f"{k}: {val_fmt}")

    if not highlights:
        return f"{header}. Không tìm thấy dòng số liệu cụ thể trong ngữ cảnh truy xuất."
    return f"{header}: " + "; ".join(highlights) + "."


def resolve_hit_image_bytes(
    hits: Sequence[RetrievalHit],
    *,
    repo_root: Path | None = None,
) -> tuple[bytes | None, Path | None]:
    """Load and VLM-pixel-bound the top hit's local image if available on disk."""
    root = (repo_root or Path.cwd()).resolve()
    for hit in hits:
        raw_uri = hit.payload.get("image_uri") or hit.payload.get("image_path")
        if not raw_uri or not isinstance(raw_uri, str):
            continue
        p = normalize_cross_platform_path(raw_uri)
        cand = p if p.is_absolute() else (root / p)
        try:
            resolved = cand.resolve()
        except OSError:
            continue
        if not resolved.is_file():
            continue
        with Image.open(resolved) as im:
            resized = smart_resize_for_vlm(im)
            buf = io.BytesIO()
            resized.save(buf, format="PNG")
            return buf.getvalue(), resolved
    return None, None


class ModelRouter:
    """Routes queries to vLLM primary, runs `verify_accounting`, and guards Gemini fallback."""

    def __init__(
        self,
        settings: GatewaySettings,
        *,
        http_client: httpx.AsyncClient | None = None,
        api_cache: IdempotentAPICache | None = None,
        budget_guard: APIBudgetGuard | None = None,
        gemini_caller: GeminiCaller | None = None,
        repo_root: Path | None = None,
    ) -> None:
        self.settings = settings
        self._owns_client = http_client is None
        self.http_client = http_client or httpx.AsyncClient(
            timeout=httpx.Timeout(settings.vllm_timeout_seconds, connect=10.0),
            limits=httpx.Limits(max_connections=100, max_keepalive_connections=40),
        )
        self.api_cache = api_cache or IdempotentAPICache(Path(settings.gateway_api_cache_db))
        self.budget_guard = budget_guard or APIBudgetGuard(
            max_budget_usd=settings.max_api_budget_usd
        )
        self._budget_lock = threading.Lock()
        self._gemini_caller = gemini_caller
        self._repo_root = repo_root or Path.cwd()

        self._rtt_lock = asyncio.Lock()
        self._cached_rtt_ms: float | None = None
        self._cached_rtt_at: float = 0.0

    async def aclose(self) -> None:
        if self._owns_client:
            await self.http_client.aclose()

    async def probe_tunnel_rtt_ms(self, *, force: bool = False) -> float | None:
        """Measure pure network/tunnel RTT (ms) via vLLM `/health` with short TTL caching."""
        if not self.settings.is_vllm_configured:
            return None
        now = time.monotonic()
        if (
            not force
            and self._cached_rtt_ms is not None
            and (now - self._cached_rtt_at) < self.settings.health_probe_ttl_seconds
        ):
            return self._cached_rtt_ms

        async with self._rtt_lock:
            now = time.monotonic()
            if (
                not force
                and self._cached_rtt_ms is not None
                and (now - self._cached_rtt_at) < self.settings.health_probe_ttl_seconds
            ):
                return self._cached_rtt_ms

            t0 = time.perf_counter()
            probe_headers: dict[str, str] = {}
            if self.settings.vllm_api_key.strip():
                probe_headers["Authorization"] = f"Bearer {self.settings.vllm_api_key.strip()}"
            try:
                resp = await self.http_client.get(
                    self.settings.vllm_health_url,
                    headers=probe_headers,
                    timeout=5.0,
                )
                if resp.status_code < 500:
                    rtt = round((time.perf_counter() - t0) * 1000.0, 3)
                    self._cached_rtt_ms = rtt
                    self._cached_rtt_at = time.monotonic()
                    return rtt
            except Exception:  # noqa: BLE001
                return self._cached_rtt_ms
        return self._cached_rtt_ms

    async def _call_vllm(
        self,
        *,
        prompt: str,
        image_bytes: bytes | None,
        extract_structured: bool,
    ) -> tuple[str, int, int, float]:
        content: Any
        if image_bytes is not None:
            b64 = base64.b64encode(image_bytes).decode("ascii")
            content = [
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                {"type": "text", "text": prompt},
            ]
        else:
            content = prompt

        max_tok = (
            self.settings.vllm_max_tokens
            if extract_structured
            else min(self.settings.vllm_max_tokens, 1024)
        )
        payload: dict[str, Any] = {
            "model": self.settings.vllm_model_name,
            "temperature": 0.0,
            "max_tokens": max_tok,
            "messages": [{"role": "user", "content": content}],
        }
        if extract_structured:
            payload["response_format"] = vllm_response_format(FinancialExtraction)

        headers: dict[str, str] = {}
        if self.settings.vllm_api_key.strip():
            headers["Authorization"] = f"Bearer {self.settings.vllm_api_key.strip()}"

        endpoint = self.settings.vllm_base_url.rstrip("/") + "/chat/completions"
        t0 = time.perf_counter()
        resp = await self.http_client.post(
            endpoint,
            json=payload,
            headers=headers,
            timeout=self.settings.vllm_timeout_seconds,
        )
        resp.raise_for_status()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        data = resp.json()
        text = str(data["choices"][0]["message"]["content"] or "")
        usage = data.get("usage") or {}
        p_tok = int(usage.get("prompt_tokens", 0) or 0)
        c_tok = int(usage.get("completion_tokens", 0) or 0)
        return text, p_tok, c_tok, elapsed_ms

    def _invoke_gemini_sdk_sync(
        self,
        *,
        model: str,
        prompt: str,
        image_bytes: bytes | None,
        extract_structured: bool,
        max_tokens: int,
    ) -> tuple[str, int, int, float]:
        api_key = (
            self.settings.gemini_api_key.strip() or os.environ.get("GEMINI_API_KEY", "").strip()
        )
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY is unset; cannot invoke Gemini fallback.")

        from google import genai
        from google.genai import types

        client = genai.Client(api_key=api_key)
        thinking_cfg = (
            types.ThinkingConfig(thinking_budget=0) if "2.5-flash" in model.lower() else None
        )
        if extract_structured:
            cfg = types.GenerateContentConfig(
                temperature=0.0,
                max_output_tokens=max_tokens,
                response_mime_type="application/json",
                response_json_schema=to_strict_json_schema(FinancialExtraction),
                thinking_config=thinking_cfg,
            )
        else:
            cfg = types.GenerateContentConfig(
                temperature=0.0,
                max_output_tokens=min(max_tokens, 1024),
                thinking_config=thinking_cfg,
            )

        contents: Any
        if image_bytes is not None:
            contents = [types.Part.from_bytes(data=image_bytes, mime_type="image/png"), prompt]
        else:
            contents = prompt

        t0 = time.perf_counter()
        resp = client.models.generate_content(model=model, contents=contents, config=cfg)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        usage = getattr(resp, "usage_metadata", None)
        p_tok = int(getattr(usage, "prompt_token_count", 0) or 0)
        cand_tok = int(getattr(usage, "candidates_token_count", 0) or 0)
        thought_tok = int(getattr(usage, "thoughts_token_count", 0) or 0)
        return str(resp.text or ""), p_tok, cand_tok + thought_tok, elapsed_ms

    async def _call_gemini_guarded(
        self,
        *,
        prompt: str,
        image_bytes: bytes | None,
        extract_structured: bool,
    ) -> tuple[str, int, int, float, float, bool]:
        """Call Gemini fallback behind IdempotentAPICache + thread-safe APIBudgetGuard."""
        model = self.settings.gemini_fallback_model
        img_hash = compute_bytes_sha256(image_bytes) if image_bytes is not None else "text_only"
        s_hash = _SCHEMA_HASH if extract_structured else _FREEFORM_SCHEMA_HASH
        cache_key = compute_cache_key(
            model=model,
            prompt=prompt,
            image_hash=img_hash,
            schema_hash=s_hash,
        )

        cached = self.api_cache.get(cache_key)
        if cached is not None:
            return (
                cached.response_text,
                cached.prompt_tokens,
                cached.completion_tokens,
                0.0,
                0.0,
                True,
            )

        est_in_tok = max(1200, len(prompt) // 3) + (1200 if image_bytes is not None else 0)
        est_out_tok = self.settings.vllm_max_tokens
        est_cost = estimate_gemini_cost_usd(model, est_in_tok, est_out_tok)
        with self._budget_lock:
            self.budget_guard.assert_can_spend(est_cost)

        if self._gemini_caller is not None:
            raw_text, p_tok, c_tok, elapsed_ms = await self._gemini_caller(
                model,
                prompt,
                image_bytes,
                extract_structured,
                self.settings.vllm_max_tokens,
            )
        else:
            raw_text, p_tok, c_tok, elapsed_ms = await asyncio.to_thread(
                self._invoke_gemini_sdk_sync,
                model=model,
                prompt=prompt,
                image_bytes=image_bytes,
                extract_structured=extract_structured,
                max_tokens=self.settings.vllm_max_tokens,
            )

        actual_cost = estimate_gemini_cost_usd(model, p_tok, c_tok)
        with self._budget_lock:
            try:
                self.budget_guard.record_spend(actual_cost)
            except BudgetExceededError:
                # Never discard an already-completed API call; saturate budget to block future calls
                self.budget_guard.spent_usd = max(
                    self.budget_guard.spent_usd, self.budget_guard.max_budget_usd
                )
        self.api_cache.put(
            cache_key=cache_key,
            model=model,
            schema_hash=s_hash,
            response_text=raw_text,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            cost_usd=actual_cost,
        )
        return raw_text, p_tok, c_tok, elapsed_ms, actual_cost, False

    async def route_and_generate(
        self,
        *,
        query: str,
        hits: Sequence[RetrievalHit],
        pipeline: PipelineType,
        extract_structured: bool,
        trace: QueryTraceContext,
    ) -> RouterResult:
        """Execute primary vLLM inference, deterministic accounting check, and guarded fallback."""
        context_text = build_context_block(hits, max_chars=self.settings.max_context_chars)
        image_bytes, _image_path = resolve_hit_image_bytes(hits, repo_root=self._repo_root)
        use_image_for_primary = pipeline == "vision" and image_bytes is not None
        top1_score = hits[0].score if hits else 0.0

        # Condition 4: Low OCR retrieval score with page image available -> direct visual fallback
        if (
            pipeline == "ocr"
            and hits
            and top1_score < self.settings.retrieval_min_score
            and image_bytes is not None
        ):
            return await self._execute_fallback(
                query=query,
                context_text=context_text,
                image_bytes=image_bytes,
                extract_structured=extract_structured,
                fallback_reason="low_retrieval_score_visual_inspect",
                trace=trace,
                primary_extraction=None,
                primary_check=None,
                primary_vllm_ms=None,
                tunnel_rtt_ms=None,
                accumulated_cost_usd=0.0,
            )

        tunnel_rtt_ms = await self.probe_tunnel_rtt_ms()
        primary_prompt = (
            build_structured_rag_prompt(
                query=query,
                context_text=context_text,
                has_image=use_image_for_primary,
            )
            if extract_structured
            else build_freeform_rag_prompt(
                query=query,
                context_text=context_text,
                has_image=use_image_for_primary,
            )
        )

        primary_extraction: FinancialExtraction | None = None
        primary_check: AccountingCheckResult | None = None
        primary_text: str | None = None
        total_vllm_ms: float = 0.0
        total_p_tok = 0
        total_c_tok = 0
        vllm_cost = 0.0
        fallback_reason: str | None = None

        max_attempts = 2 if extract_structured else 1
        current_prompt = primary_prompt
        for attempt in range(max_attempts):
            with trace.span(
                SPAN_LLM_VLLM,
                as_type="generation",
                model=self.settings.vllm_model_name,
            ) as gen_span:
                try:
                    raw_text, p_tok, c_tok, http_ms = await self._call_vllm(
                        prompt=current_prompt,
                        image_bytes=image_bytes if use_image_for_primary else None,
                        extract_structured=extract_structured,
                    )
                except httpx.HTTPStatusError as exc:
                    status_code = exc.response.status_code
                    gen_span.set_error(f"vLLM HTTP {status_code}: {exc}")
                    gen_span.set_attributes(
                        {
                            "model_version": self.settings.vllm_model_name,
                            "tunnel_rtt_ms": tunnel_rtt_ms,
                            "http_status": status_code,
                            "attempt": attempt + 1,
                        }
                    )
                    # Do NOT silently hide 4xx config bugs (e.g. 404 wrong VLLM_MODEL_NAME)
                    # behind paid Gemini fallback; only fall back on 5xx / timeout / transport.
                    if 400 <= status_code < 500:
                        detail_preview = exc.response.text[:300]
                        raise UpstreamUnavailableError(
                            f"vLLM rejected request with HTTP {status_code} "
                            f"(model={self.settings.vllm_model_name}): {detail_preview}"
                        ) from exc
                    fallback_reason = "vllm_error"
                    break
                except (httpx.TimeoutException, httpx.TransportError) as exc:
                    gen_span.set_error(f"vLLM transport/timeout error: {exc}")
                    gen_span.set_attributes(
                        {
                            "model_version": self.settings.vllm_model_name,
                            "tunnel_rtt_ms": tunnel_rtt_ms,
                            "attempt": attempt + 1,
                        }
                    )
                    fallback_reason = "vllm_error"
                    break

                rtt_subtract = tunnel_rtt_ms or 0.0
                inf_ms = round(max(0.0, http_ms - rtt_subtract), 3)
                step_cost = estimate_vllm_cost_usd(inf_ms)
                total_vllm_ms += inf_ms
                total_p_tok += p_tok
                total_c_tok += c_tok
                vllm_cost += step_cost

                gen_span.set_generation_details(
                    model=self.settings.vllm_model_name,
                    prompt_tokens=p_tok,
                    completion_tokens=c_tok,
                    cost_usd=step_cost,
                    metadata={
                        "model_version": self.settings.vllm_model_name,
                        "ttft_ms": inf_ms,
                        "vllm_inference_ms": inf_ms,
                        "tunnel_rtt_ms": tunnel_rtt_ms,
                        "prompt_tokens": p_tok,
                        "completion_tokens": c_tok,
                        "cost_usd": step_cost,
                        "attempt": attempt + 1,
                    },
                )

            if not extract_structured:
                primary_text = raw_text.strip()
                break

            cleaned = strip_json_fences(raw_text)
            try:
                primary_extraction = FinancialExtraction.model_validate_json(cleaned)
                break
            except ValidationError as exc:
                if attempt + 1 < max_attempts:
                    current_prompt = build_structured_rag_prompt(
                        query=query,
                        context_text=context_text,
                        has_image=use_image_for_primary,
                        repair_error=str(exc),
                    )
                    continue
                fallback_reason = "schema_validation_failed"

        # Deterministic Python accounting check (runs ONLY after valid FinancialExtraction)
        if primary_extraction is not None:
            with trace.span(SPAN_VERIFY_ACCOUNTING) as acc_span:
                primary_check = verify_accounting(primary_extraction)
                acc_span.set_attributes(
                    {
                        "accounting_status": primary_check.status.value,
                        "max_relative_error": primary_check.max_relative_error,
                        "checks_evaluated": primary_check.checks_evaluated,
                    }
                )
            # CRITICAL INVARIANT: Trigger fallback ONLY on MISMATCH; NEVER on NOT_APPLICABLE!
            if primary_check.status == AccountingCheckStatus.MISMATCH:
                fallback_reason = "accounting_mismatch"

        if fallback_reason is None:
            answer = (
                synthesize_answer_from_extraction(primary_extraction, primary_check)
                if primary_extraction is not None and primary_check is not None
                else (primary_text or "")
            )
            return RouterResult(
                answer=answer,
                extraction=primary_extraction,
                accounting_check=primary_check,
                model_used=self.settings.vllm_model_name,
                fallback_triggered=False,
                fallback_reason=None,
                vllm_inference_ms=round(total_vllm_ms, 3),
                tunnel_rtt_ms=tunnel_rtt_ms,
                prompt_tokens=total_p_tok,
                completion_tokens=total_c_tok,
                cost_usd=round(vllm_cost, 8),
            )

        return await self._execute_fallback(
            query=query,
            context_text=context_text,
            image_bytes=image_bytes,
            extract_structured=extract_structured,
            fallback_reason=fallback_reason,
            trace=trace,
            primary_extraction=primary_extraction,
            primary_check=primary_check,
            primary_vllm_ms=round(total_vllm_ms, 3) if total_vllm_ms > 0 else None,
            tunnel_rtt_ms=tunnel_rtt_ms,
            accumulated_cost_usd=vllm_cost,
        )

    async def _execute_fallback(
        self,
        *,
        query: str,
        context_text: str,
        image_bytes: bytes | None,
        extract_structured: bool,
        fallback_reason: str,
        trace: QueryTraceContext,
        primary_extraction: FinancialExtraction | None,
        primary_check: AccountingCheckResult | None,
        primary_vllm_ms: float | None,
        tunnel_rtt_ms: float | None,
        accumulated_cost_usd: float,
    ) -> RouterResult:
        fallback_prompt = (
            build_structured_rag_prompt(
                query=query,
                context_text=context_text,
                has_image=image_bytes is not None,
            )
            if extract_structured
            else build_freeform_rag_prompt(
                query=query,
                context_text=context_text,
                has_image=image_bytes is not None,
            )
        )
        gem_model = self.settings.gemini_fallback_model

        with trace.span(
            SPAN_FALLBACK_GEMINI,
            as_type="generation",
            model=gem_model,
            metadata={"fallback_reason": fallback_reason, "gemini_model": gem_model},
        ) as fb_span:
            try:
                raw_text, p_tok, c_tok, elapsed_ms, gem_cost, cache_hit = (
                    await self._call_gemini_guarded(
                        prompt=fallback_prompt,
                        image_bytes=image_bytes,
                        extract_structured=extract_structured,
                    )
                )
            except BudgetExceededError as exc:
                fb_span.set_error(str(exc))
                if primary_extraction is not None and primary_check is not None:
                    return RouterResult(
                        answer=synthesize_answer_from_extraction(primary_extraction, primary_check),
                        extraction=primary_extraction,
                        accounting_check=primary_check,
                        model_used=self.settings.vllm_model_name,
                        fallback_triggered=False,
                        fallback_reason=f"{fallback_reason}:budget_exceeded",
                        vllm_inference_ms=primary_vllm_ms,
                        tunnel_rtt_ms=tunnel_rtt_ms,
                        prompt_tokens=0,
                        completion_tokens=0,
                        cost_usd=round(accumulated_cost_usd, 8),
                    )
                raise UpstreamUnavailableError(
                    f"Primary vLLM failed ({fallback_reason}) and Gemini fallback blocked by "
                    f"budget cap: {exc}"
                ) from exc
            except Exception as exc:  # noqa: BLE001
                fb_span.set_error(str(exc))
                if primary_extraction is not None and primary_check is not None:
                    return RouterResult(
                        answer=synthesize_answer_from_extraction(primary_extraction, primary_check),
                        extraction=primary_extraction,
                        accounting_check=primary_check,
                        model_used=self.settings.vllm_model_name,
                        fallback_triggered=False,
                        fallback_reason=f"{fallback_reason}:gemini_unavailable",
                        vllm_inference_ms=primary_vllm_ms,
                        tunnel_rtt_ms=tunnel_rtt_ms,
                        prompt_tokens=0,
                        completion_tokens=0,
                        cost_usd=round(accumulated_cost_usd, 8),
                    )
                raise UpstreamUnavailableError(
                    f"Primary vLLM failed ({fallback_reason}) and Gemini fallback failed: {exc}"
                ) from exc

            fb_span.set_generation_details(
                model=gem_model,
                prompt_tokens=p_tok,
                completion_tokens=c_tok,
                cost_usd=gem_cost,
                metadata={
                    "fallback_reason": fallback_reason,
                    "gemini_model": gem_model,
                    "prompt_tokens": p_tok,
                    "completion_tokens": c_tok,
                    "cost_usd": gem_cost,
                    "latency_ms": round(elapsed_ms, 3),
                    "api_cache_hit": cache_hit,
                },
            )

        total_cost = round(accumulated_cost_usd + gem_cost, 8)
        if not extract_structured:
            return RouterResult(
                answer=raw_text.strip(),
                extraction=None,
                accounting_check=None,
                model_used=gem_model,
                fallback_triggered=True,
                fallback_reason=fallback_reason,
                vllm_inference_ms=primary_vllm_ms,
                tunnel_rtt_ms=tunnel_rtt_ms,
                prompt_tokens=p_tok,
                completion_tokens=c_tok,
                cost_usd=total_cost,
            )

        try:
            fb_extraction = FinancialExtraction.model_validate_json(strip_json_fences(raw_text))
        except ValidationError as exc:
            raise UpstreamUnavailableError(
                f"Gemini fallback returned invalid FinancialExtraction JSON: {exc}"
            ) from exc

        with trace.span(SPAN_VERIFY_ACCOUNTING) as acc_span:
            fb_check = verify_accounting(fb_extraction)
            acc_span.set_attributes(
                {
                    "accounting_status": fb_check.status.value,
                    "max_relative_error": fb_check.max_relative_error,
                    "checks_evaluated": fb_check.checks_evaluated,
                    "source": "gemini_fallback",
                }
            )

        return RouterResult(
            answer=synthesize_answer_from_extraction(fb_extraction, fb_check),
            extraction=fb_extraction,
            accounting_check=fb_check,
            model_used=gem_model,
            fallback_triggered=True,
            fallback_reason=fallback_reason,
            vllm_inference_ms=primary_vllm_ms,
            tunnel_rtt_ms=tunnel_rtt_ms,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            cost_usd=total_cost,
        )
