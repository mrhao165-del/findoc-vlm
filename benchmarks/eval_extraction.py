"""Baseline #0 & Post-Training Extraction Evaluator CLI (Phase 1 & Phase 3 Table 1)."""

from __future__ import annotations

import argparse
import base64
import json
import os
import time
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Literal

import httpx
from dotenv import load_dotenv
from PIL import Image

from src.contracts.api_cache import (
    APIBudgetGuard,
    IdempotentAPICache,
    compute_cache_key,
    compute_file_sha256,
)
from src.contracts.constants import (
    DEFAULT_MAX_API_BUDGET_USD,
    IMAGE_DPI,
    VLM_MAX_PIXELS,
    VLM_MIN_PIXELS,
)
from src.contracts.financial import (
    FinancialExtraction,
    schema_sha256,
    to_strict_json_schema,
    vllm_response_format,
)
from src.contracts.provenance import (
    BenchmarkReport,
    build_provenance,
    detect_runtime_gpu_label,
    normalize_cross_platform_path,
    resolve_mlflow_tracking_uri,
)
from src.eval.metrics import (
    AggregateEvalMetrics,
    SampleEvalResult,
    aggregate_metrics,
    evaluate_sample,
)

# Reference pricing USD per 1M tokens (updated conservatively for dry-run estimates)
GEMINI_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gemini-3.5-flash-lite": (0.10, 0.40),
    "gemini-3.5-flash": (0.30, 2.50),
    "gemini-2.5-flash": (0.30, 2.50),
    "gemini-2.5-flash-lite": (0.10, 0.40),
    "gemini-2.5-pro": (1.25, 10.00),
    "gemini-3.1-pro-preview": (1.25, 10.00),
}
_DEFAULT_EST_INPUT_TOKENS = 1600
_DEFAULT_EST_OUTPUT_TOKENS = 550
_UNCONSTRAINED_SCHEMA_TAG = "unconstrained_raw_json_v1"

EXTRACTION_PROMPT = (
    "You are a Vietnamese financial document extraction engine.\n"
    "Extract ALL financial statement metadata, line items, and totals visible in this image "
    "into a SINGLE JSON object with exact keys:\n"
    "{\n"
    '  "company_ticker": string|null,\n'
    '  "company_name": string|null,\n'
    '  "fiscal_year": integer|null,\n'
    '  "fiscal_period": string|null,\n'
    '  "primary_period_label": string|null,\n'
    '  "statement_type": "balance_sheet"|"income_statement"|"cash_flow"|"invoice"|'
    '"financial_note"|"other",\n'
    '  "currency_unit": "VND"|"thousand_VND"|"million_VND"|"billion_VND"|"USD"|"unknown",\n'
    '  "is_partial_table": boolean,\n'
    '  "line_items": [{"code": string|null, "label_vi": string, "label_norm": string|null, '
    '"period_label": string, "value": number|null, "is_total_row": boolean}],\n'
    '  "reported_totals": {"total_assets": number|null, '
    '"total_liabilities_and_equity": number|null, "total_current_assets": number|null, '
    '"total_non_current_assets": number|null, "total_liabilities": number|null, '
    '"total_equity": number|null, "net_revenue": number|null, "cogs": number|null, '
    '"gross_profit": number|null, "beginning_cash": number|null, '
    '"net_cash_change": number|null, "ending_cash": number|null, '
    '"invoice_subtotal": number|null, "invoice_tax": number|null, "invoice_total": number|null}\n'
    "}\n"
    "Rules:\n"
    "1. Preserve exact Vietnamese `label_vi` strings and VAS accounting `code` when shown.\n"
    "2. Identify `primary_period_label` as the most recent reporting period column on the page.\n"
    "3. Populate `reported_totals` ONLY from the `primary_period_label` column (never mix years).\n"
    "4. Set `is_partial_table=true` if the page is a continuation or lacks total lines.\n"
    "5. Output ONLY raw JSON (no markdown fences or commentary)."
)


def _estimate_gemini_cost_usd(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    in_rate, out_rate = GEMINI_PRICING_PER_1M.get(model, (0.30, 2.50))
    return (prompt_tokens / 1_000_000.0) * in_rate + (completion_tokens / 1_000_000.0) * out_rate


def _load_labeled_records(
    manifest_path: Path, limit: int | None
) -> tuple[list[dict[str, Any]], str]:
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Manifest not found at {manifest_path}. "
            "Run `python -m src.data.prepare_corpus_a` and `python -m src.data.group_split` first."
        )
    if manifest_path.suffix == ".jsonl":
        raw = [
            json.loads(line)
            for line in manifest_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        dvc_hash = compute_file_sha256(manifest_path)
    else:
        obj = json.loads(manifest_path.read_text(encoding="utf-8"))
        raw = obj.get("records", [])
        dvc_hash = str(obj.get("manifest_sha256") or compute_file_sha256(manifest_path))

    labeled = [r for r in raw if r.get("gt_extraction") is not None]
    if limit is not None:
        labeled = labeled[:limit]
    if not labeled:
        raise ValueError(
            f"Manifest {manifest_path} contains 0 labeled records (`gt_extraction != null`). "
            "Cannot evaluate extraction without real ground truth."
        )
    return labeled, dvc_hash


def _build_gemini_config(*, model: str, constrained: bool) -> Any:
    from google.genai import types

    # Only disable thinking explicitly for 2.5-flash; 3.5-flash-lite rejects thinking_budget=0
    thinking_cfg = (
        types.ThinkingConfig(thinking_budget=0) if "2.5-flash" in model.lower() else None
    )
    if constrained:
        return types.GenerateContentConfig(
            temperature=0.0,
            response_mime_type="application/json",
            response_json_schema=to_strict_json_schema(FinancialExtraction),
            thinking_config=thinking_cfg,
        )
    return types.GenerateContentConfig(temperature=0.0, thinking_config=thinking_cfg)


def _is_permanent_client_error(exc: Exception) -> bool:
    code = getattr(exc, "code", None)
    if isinstance(code, int) and code in (400, 401, 403, 404):
        return True
    msg = str(exc)
    return any(tok in msg for tok in ("400 INVALID_ARGUMENT", "401 ", "403 ", "404 NOT_FOUND"))


def _call_gemini_single(
    *,
    client: Any,
    model: str,
    image_path: Path,
    constrained: bool,
) -> tuple[str, int, int, float]:
    from google.genai import types

    img_bytes = image_path.read_bytes()
    mime_type = "image/png" if image_path.suffix.lower() == ".png" else "image/jpeg"
    part = types.Part.from_bytes(data=img_bytes, mime_type=mime_type)
    config = _build_gemini_config(model=model, constrained=constrained)

    rate_limit_backoffs = (5.0, 15.0, 30.0, 60.0)
    last_err: Exception | None = None
    for attempt in range(5):
        try:
            t0 = time.perf_counter()
            resp = client.models.generate_content(
                model=model,
                contents=[part, EXTRACTION_PROMPT],
                config=config,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            usage = getattr(resp, "usage_metadata", None)
            p_tok = int(getattr(usage, "prompt_token_count", 0) or 0)
            cand_tok = int(getattr(usage, "candidates_token_count", 0) or 0)
            thought_tok = int(getattr(usage, "thoughts_token_count", 0) or 0)
            c_tok = cand_tok + thought_tok
            text = resp.text or ""
            return text, p_tok, c_tok, elapsed_ms
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            if _is_permanent_client_error(exc):
                raise RuntimeError(
                    f"Permanent Gemini API error for {image_path} ({model}): {exc}"
                ) from exc
            if attempt == 4:
                break
            msg = str(exc)
            is_rate_limit = getattr(exc, "code", None) == 429 or any(
                tok in msg for tok in ("429", "RESOURCE_EXHAUSTED")
            )
            sleep_s = (
                rate_limit_backoffs[attempt] if is_rate_limit else min(30.0, 2.0 * (2**attempt))
            )
            time.sleep(sleep_s)
    raise RuntimeError(f"Gemini API call failed after retries for {image_path}: {last_err}")


def _call_vllm_single(
    *,
    base_url: str,
    api_key: str,
    model: str,
    image_path: Path,
    constrained: bool,
    max_tokens: int = 4096,
    timeout_s: float = 300.0,
    http_client: httpx.Client | None = None,
) -> tuple[str, int, int, float]:
    b64 = base64.b64encode(image_path.read_bytes()).decode("ascii")
    mime_type = "image/png" if image_path.suffix.lower() == ".png" else "image/jpeg"
    payload: dict[str, Any] = {
        "model": model,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:{mime_type};base64,{b64}"}},
                    {"type": "text", "text": EXTRACTION_PROMPT},
                ],
            }
        ],
    }
    if constrained:
        payload["response_format"] = vllm_response_format(FinancialExtraction)

    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    endpoint = base_url.rstrip("/") + "/chat/completions"

    last_err: Exception | None = None
    for attempt in range(3):
        t0 = time.perf_counter()
        try:
            if http_client is not None:
                resp = http_client.post(endpoint, json=payload, headers=headers)
            else:
                with httpx.Client(timeout=timeout_s) as owned_client:
                    resp = owned_client.post(endpoint, json=payload, headers=headers)
            resp.raise_for_status()
            data = resp.json()
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            text = str(data["choices"][0]["message"]["content"] or "")
            usage = data.get("usage", {})
            return (
                text,
                int(usage.get("prompt_tokens", 0) or 0),
                int(usage.get("completion_tokens", 0) or 0),
                elapsed_ms,
            )
        except httpx.HTTPStatusError as exc:
            last_err = exc
            if exc.response.status_code < 500 or attempt == 2:
                raise
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            last_err = exc
            if attempt == 2:
                raise
        time.sleep(float(1 << attempt))
    raise RuntimeError(f"vLLM call failed after retries for {image_path}: {last_err}")


def _validate_eval_image(img_path: Path) -> tuple[int, int]:
    if not img_path.exists():
        raise FileNotFoundError(f"Missing evaluation image: {img_path}")
    with Image.open(img_path) as im:
        w, h = im.size
        px = w * h
        if px > VLM_MAX_PIXELS:
            raise ValueError(
                f"Image {img_path} pixels={px} exceeds VLM_MAX_PIXELS={VLM_MAX_PIXELS} "
                f"at IMAGE_DPI={IMAGE_DPI}"
            )
        if px < VLM_MIN_PIXELS:
            warnings.warn(
                f"Image {img_path} pixels={px} below VLM_MIN_PIXELS={VLM_MIN_PIXELS} "
                "(extreme aspect ratio crop); proceeding without OOM risk.",
                stacklevel=3,
            )
    return w, h


def _resolve_eval_image_path(raw_path: str | Path, *, repo_root: Path | None = None) -> Path:
    p = normalize_cross_platform_path(raw_path)
    if p.exists() or p.is_absolute() or repo_root is None:
        return p
    cand = repo_root / p
    return cand if cand.exists() else p


def _clamp_vllm_max_tokens(
    requested_max_tokens: int, *, img_width: int, img_height: int, max_model_len: int
) -> int:
    visual_toks = max(1, ((img_width + 27) // 28) * ((img_height + 27) // 28))
    est_prompt_and_overhead = 560
    budget = max(512, max_model_len - visual_toks - est_prompt_and_overhead)
    return min(requested_max_tokens, budget)


def _estimate_vllm_sample_cost_usd(
    latency_ms: float, *, concurrency: int, gpu_hourly_rate_usd: float = 0.80
) -> float:
    eff_gpu_s = (max(0.0, latency_ms) / 1000.0) / float(max(1, concurrency))
    return (eff_gpu_s / 3600.0) * gpu_hourly_rate_usd


def _evaluate_style(
    *,
    records: list[dict[str, Any]],
    provider: Literal["gemini", "vllm", "hf_local"],
    model: str,
    constrained: bool,
    cache: IdempotentAPICache,
    budget_guard: APIBudgetGuard,
    dry_run: bool,
    gpu_type: str,
    concurrency: int = 1,
    max_tokens: int = 6000,
    max_model_len: int = 8192,
    repo_root: Path | None = None,
) -> tuple[AggregateEvalMetrics | None, dict[str, Any]]:
    style_name = "constrained" if constrained else "unconstrained"
    s_hash = schema_sha256(FinancialExtraction) if constrained else _UNCONSTRAINED_SCHEMA_TAG

    cached_count = 0
    prepared_keys: list[tuple[Path, str]] = []
    for rec in records:
        img_path = _resolve_eval_image_path(rec["image_path"], repo_root=repo_root)
        img_hash = str(rec.get("image_sha256") or compute_file_sha256(img_path))
        key = compute_cache_key(
            model=f"{provider}:{model}",
            prompt=EXTRACTION_PROMPT,
            image_hash=img_hash,
            schema_hash=s_hash,
        )
        prepared_keys.append((img_path, key))
        if cache.get(key) is not None:
            cached_count += 1

    in_rate, out_rate = GEMINI_PRICING_PER_1M.get(model, (0.30, 2.50))
    dry_est: dict[str, Any] = dict(
        APIBudgetGuard.estimate_batch_cost(
            sample_count=len(records),
            cached_count=cached_count,
            avg_input_tokens=_DEFAULT_EST_INPUT_TOKENS,
            avg_output_tokens=_DEFAULT_EST_OUTPUT_TOKENS,
            input_usd_per_1m=in_rate if provider == "gemini" else 0.0,
            output_usd_per_1m=out_rate if provider == "gemini" else 0.0,
        )
    )
    dry_est["style"] = style_name
    if dry_run:
        return None, dry_est

    client: Any = None
    if provider == "gemini" and cached_count < len(records):
        api_key = os.environ.get("GEMINI_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError(
                "GEMINI_API_KEY is missing or empty in environment / .env. "
                "Per AGENTS.md, stopping instead of mocking API responses."
            )
        from google import genai

        client = genai.Client(api_key=api_key)
    elif provider == "hf_local":
        raise RuntimeError(
            "hf_local execution requires GPU (run via notebooks/03_colab_vllm_serve_bench.ipynb "
            "or serve with `--provider vllm`). Refusing CPU fallback."
        )

    vllm_url = os.environ.get("VLLM_BASE_URL", "http://127.0.0.1:8000/v1").strip()
    vllm_key = os.environ.get("VLLM_API_KEY", "not-needed").strip()

    total_records = len(records)
    raw_outcomes: list[tuple[str, int, int, float, float] | None] = [None] * total_records
    uncached_indices: list[int] = []
    style_hits = 0
    image_dims: dict[int, tuple[int, int]] = {}

    for idx, (_rec, (img_path, key)) in enumerate(zip(records, prepared_keys, strict=True)):
        image_dims[idx] = _validate_eval_image(img_path)
        cached = cache.get(key)
        if cached is not None:
            raw_outcomes[idx] = (
                cached.response_text,
                cached.prompt_tokens,
                cached.completion_tokens,
                cached.cost_usd,
                0.0,
            )
            style_hits += 1
        else:
            uncached_indices.append(idx)

    new_calls = 0
    marginal_spend = 0.0
    wall_clock_s = 0.0
    batch_t0 = time.perf_counter()

    if uncached_indices:
        if provider == "vllm" and concurrency > 1:
            limits = httpx.Limits(
                max_connections=concurrency + 4,
                max_keepalive_connections=concurrency + 2,
            )
            with (
                httpx.Client(
                    timeout=httpx.Timeout(300.0, connect=30.0), limits=limits
                ) as http_pool,
                ThreadPoolExecutor(max_workers=concurrency) as pool,
            ):
                fut_map = {
                    pool.submit(
                        _call_vllm_single,
                        base_url=vllm_url,
                        api_key=vllm_key,
                        model=model,
                        image_path=prepared_keys[i][0],
                        constrained=constrained,
                        max_tokens=_clamp_vllm_max_tokens(
                            max_tokens,
                            img_width=image_dims[i][0],
                            img_height=image_dims[i][1],
                            max_model_len=max_model_len,
                        ),
                        http_client=http_pool,
                    ): i
                    for i in uncached_indices
                }
                for done_num, fut in enumerate(as_completed(fut_map), start=1):
                    idx = fut_map[fut]
                    raw_text, p_tok, c_tok, latency_ms = fut.result()
                    est_vllm_cost = _estimate_vllm_sample_cost_usd(
                        latency_ms, concurrency=concurrency
                    )
                    cache.put(
                        cache_key=prepared_keys[idx][1],
                        model=f"{provider}:{model}",
                        schema_hash=s_hash,
                        response_text=raw_text,
                        prompt_tokens=p_tok,
                        completion_tokens=c_tok,
                        cost_usd=est_vllm_cost,
                    )
                    # Live batch uses exact measured `wall_clock_s`, so pass 0.0 here to avoid 2x
                    raw_outcomes[idx] = (raw_text, p_tok, c_tok, 0.0, latency_ms)
                    new_calls += 1
                    completed_total = style_hits + done_num
                    if completed_total % 20 == 0 or done_num == len(uncached_indices):
                        print(
                            f"[{style_name}] {completed_total}/{total_records} | "
                            f"hits={style_hits} new={new_calls} concurrency={concurrency}",
                            flush=True,
                        )
        else:
            for done_num, idx in enumerate(uncached_indices, start=1):
                img_path, key = prepared_keys[idx]
                if provider == "gemini":
                    est_single = _estimate_gemini_cost_usd(
                        model, _DEFAULT_EST_INPUT_TOKENS, _DEFAULT_EST_OUTPUT_TOKENS
                    )
                    budget_guard.assert_can_spend(est_single)
                    raw_text, p_tok, c_tok, latency_ms = _call_gemini_single(
                        client=client, model=model, image_path=img_path, constrained=constrained
                    )
                    unit_cost_usd = _estimate_gemini_cost_usd(model, p_tok, c_tok)
                    cache.put(
                        cache_key=key,
                        model=f"{provider}:{model}",
                        schema_hash=s_hash,
                        response_text=raw_text,
                        prompt_tokens=p_tok,
                        completion_tokens=c_tok,
                        cost_usd=unit_cost_usd,
                    )
                    budget_guard.record_spend(unit_cost_usd)
                    marginal_spend += unit_cost_usd
                else:
                    raw_text, p_tok, c_tok, latency_ms = _call_vllm_single(
                        base_url=vllm_url,
                        api_key=vllm_key,
                        model=model,
                        image_path=img_path,
                        constrained=constrained,
                        max_tokens=_clamp_vllm_max_tokens(
                            max_tokens,
                            img_width=image_dims[idx][0],
                            img_height=image_dims[idx][1],
                            max_model_len=max_model_len,
                        ),
                    )
                    est_vllm_cost = _estimate_vllm_sample_cost_usd(latency_ms, concurrency=1)
                    unit_cost_usd = 0.0
                    cache.put(
                        cache_key=key,
                        model=f"{provider}:{model}",
                        schema_hash=s_hash,
                        response_text=raw_text,
                        prompt_tokens=p_tok,
                        completion_tokens=c_tok,
                        cost_usd=est_vllm_cost,
                    )
                raw_outcomes[idx] = (raw_text, p_tok, c_tok, unit_cost_usd, latency_ms)
                new_calls += 1
                completed_total = style_hits + done_num
                if completed_total % 20 == 0 or done_num == len(uncached_indices):
                    print(
                        f"[{style_name}] {completed_total}/{total_records} | "
                        f"hits={style_hits} new={new_calls} | "
                        f"marginal=${marginal_spend:.4f} total=${budget_guard.spent_usd:.4f}",
                        flush=True,
                    )

    wall_clock_s = time.perf_counter() - batch_t0
    if not uncached_indices:
        print(
            f"[{style_name}] {total_records}/{total_records} | "
            f"hits={style_hits} new=0 (100% cache hit)",
            flush=True,
        )

    per_sample: list[SampleEvalResult] = []
    for rec, outcome in zip(records, raw_outcomes, strict=True):
        assert outcome is not None
        raw_text, p_tok, c_tok, unit_cost_usd, latency_ms = outcome
        gt_ext = FinancialExtraction.model_validate(rec["gt_extraction"])
        sample_res = evaluate_sample(
            record_id=str(rec["record_id"]),
            raw_output=raw_text,
            gt_extraction=gt_ext,
            gt_html=rec.get("gt_html"),
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            cost_usd=unit_cost_usd,
            latency_ms=latency_ms,
        )
        per_sample.append(sample_res)

    agg = aggregate_metrics(
        per_sample,
        eval_mode=style_name,
        gpu_seconds_total=wall_clock_s if (provider == "vllm" and new_calls > 0) else 0.0,
    )
    meta = {
        "style": style_name,
        "gpu_type": gpu_type,
        "concurrency": concurrency if provider == "vllm" else 1,
        "max_tokens": max_tokens if provider == "vllm" else None,
        "wall_clock_seconds": round(wall_clock_s, 3),
        "cache_hits": style_hits,
        "new_network_calls": new_calls,
        "marginal_spend_usd": round(marginal_spend, 6),
    }
    return agg, meta


def _format_table1_markdown(
    *,
    provenance: dict[str, Any],
    variants: dict[str, dict[str, Any]],
) -> str:
    lines = [
        f"# Table 1 — Post-Training & Structured Extraction Benchmark ({provenance['mode']})",
        "",
        f"- **Git Commit:** `{provenance['git_commit']}` (dirty={provenance['git_dirty']})",
        f"- **Locked Test Manifest SHA:** `{provenance['dvc_data_hash'][:16]}` | "
        f"**Samples:** `{provenance['sample_size']}`",
        f"- **Pixel Parity:** `IMAGE_DPI={provenance['image_dpi']}`, "
        f"`VLM_MIN_PIXELS={provenance['vlm_min_pixels']}`, "
        f"`VLM_MAX_PIXELS={provenance['vlm_max_pixels']}`",
        f"- **Timestamp UTC:** `{provenance['timestamp_utc']}`",
        "",
        "| Model Variant | Unconstrained JSON Validity (%) | Constrained Field F1 | "
        "Table TEDS (Full / Struct) | Accounting Check Verified Rate (%) | "
        "Cost / 1,000 Pages (USD) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for label, entry in variants.items():
        styles = entry.get("styles", {})
        unc = (styles.get("unconstrained") or {}).get("metrics", {})
        con = (styles.get("constrained") or {}).get("metrics", {})
        primary = con if con else unc

        jv_val = unc.get("unconstrained_json_validity_rate")
        jv_str = f"{jv_val * 100:.1f}%" if jv_val is not None else "TBD"
        f1_val = primary.get("field_f1")
        f1_str = f"{f1_val:.4f}" if f1_val is not None else "TBD"

        t_full = primary.get("mean_teds_full")
        t_struct = primary.get("mean_teds_struct")
        teds_str = (
            f"{t_full:.4f} (Struct {t_struct:.4f})"
            if t_full is not None and t_struct is not None
            else "TBD"
        )
        acc_rate = primary.get("accounting_verified_rate")
        if acc_rate is not None:
            v_cnt = primary.get("accounting_verified_count", 0)
            a_cnt = primary.get("accounting_applicable_count", 0)
            acc_str = f"{acc_rate * 100:.1f}% ({v_cnt}/{a_cnt})"
        else:
            acc_str = "N/A"
        cost_val = primary.get("cost_per_1k_pages_usd")
        cost_str = f"${cost_val:.4f}" if cost_val is not None else "TBD"
        lines.append(
            f"| {label} | {jv_str} | {f1_str} | {teds_str} | {acc_str} | {cost_str} |"
        )
    return "\n".join(lines) + "\n"


def upsert_table1_report(
    *,
    table1_json_path: Path,
    variant_label: str,
    provider: str,
    model: str,
    gpu_type: str,
    provenance: dict[str, Any],
    results_by_style: dict[str, dict[str, Any]],
    seed_gemini_report: Path | None = None,
) -> Path:
    """Upsert a model variant row into consolidated Table 1 JSON & Markdown reports."""
    variants: dict[str, dict[str, Any]] = {}
    if table1_json_path.exists():
        try:
            existing = json.loads(table1_json_path.read_text(encoding="utf-8"))
            variants = dict(existing.get("metrics", {}).get("variants", {}))
        except Exception:  # noqa: BLE001
            variants = {}
    elif seed_gemini_report is not None and seed_gemini_report.exists():
        try:
            gem = json.loads(seed_gemini_report.read_text(encoding="utf-8"))
            gem_metrics = gem.get("metrics", {})
            gem_model = str(gem_metrics.get("model") or "gemini-3.5-flash-lite")
            variants[f"Frontier API ({gem_model})"] = {
                "provider": str(gem_metrics.get("provider") or "gemini"),
                "model": gem_model,
                "gpu_type": str(gem.get("provenance", {}).get("gpu_type") or "CPU-API"),
                "styles": gem_metrics.get("styles", {}),
            }
        except Exception:  # noqa: BLE001
            variants = {}

    variants[variant_label] = {
        "provider": provider,
        "model": model,
        "gpu_type": gpu_type,
        "styles": results_by_style,
    }

    table1_json_path.parent.mkdir(parents=True, exist_ok=True)
    consolidated = {
        "provenance": provenance,
        "metrics": {"variants": variants},
    }
    table1_json_path.write_text(
        json.dumps(consolidated, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    table1_md_path = table1_json_path.with_suffix(".md")
    table1_md_path.write_text(
        _format_table1_markdown(provenance=provenance, variants=variants),
        encoding="utf-8",
    )
    return table1_md_path


def _format_markdown_report(
    *,
    provider: str,
    model: str,
    mode: str,
    provenance: dict[str, Any],
    results_by_style: dict[str, dict[str, Any]],
) -> str:
    lines = [
        f"# Extraction Baseline Report — `{provider}:{model}` (`--mode {mode}`)",
        "",
        f"- **Git Commit:** `{provenance['git_commit']}` (dirty={provenance['git_dirty']})",
        f"- **DVC / Manifest SHA:** `{provenance['dvc_data_hash'][:16]}`",
        f"- **GPU / Runtime:** `{provenance['gpu_type']}` | "
        f"**Samples:** `{provenance['sample_size']}`",
        f"- **Pixel Parity:** `IMAGE_DPI={provenance['image_dpi']}`, "
        f"`VLM_MIN_PIXELS={provenance['vlm_min_pixels']}`, "
        f"`VLM_MAX_PIXELS={provenance['vlm_max_pixels']}`",
        f"- **Timestamp UTC:** `{provenance['timestamp_utc']}`",
        "",
        "| Eval Style | JSON Validity (%) | Field F1 | TEDS-Struct | TEDS-Full | "
        "Accounting Verified (%) | Cost / 1K Pages ($) | Cache Hits / Calls |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for style, payload in results_by_style.items():
        m = payload["metrics"]
        meta = payload["run_meta"]
        jv = (
            f"{m['unconstrained_json_validity_rate'] * 100:.1f}%"
            if m["unconstrained_json_validity_rate"] is not None
            else "N/A (constrained)"
        )
        if m["accounting_verified_rate"] is not None:
            pct = m["accounting_verified_rate"] * 100
            v_cnt = m["accounting_verified_count"]
            a_cnt = m["accounting_applicable_count"]
            acc = f"{pct:.1f}% ({v_cnt}/{a_cnt})"
        else:
            acc = "N/A (0 applicable)"
        lines.append(
            f"| `{style}` | {jv} | {m['field_f1']:.4f} | {m['mean_teds_struct']:.4f} | "
            f"{m['mean_teds_full']:.4f} | {acc} | ${m['cost_per_1k_pages_usd']:.4f} | "
            f"{meta['cache_hits']} hits / {meta['new_network_calls']} new |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    load_dotenv(repo_root / ".env", override=False)

    parser = argparse.ArgumentParser(
        description="Evaluate VLM / Gemini extraction against Table 1."
    )
    parser.add_argument("--provider", choices=["gemini", "vllm", "hf_local"], default="gemini")
    parser.add_argument(
        "--model",
        type=str,
        default=os.environ.get("GEMINI_BASELINE_MODEL", "gemini-3.5-flash-lite"),
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/processed/splits/test_manifest.json"),
    )
    parser.add_argument("--mode", choices=["smoke", "full"], default="smoke")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--eval-style",
        choices=["unconstrained", "constrained", "both"],
        default="both",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--max-budget-usd",
        type=float,
        default=float(os.environ.get("MAX_API_BUDGET_USD", DEFAULT_MAX_API_BUDGET_USD)),
    )
    parser.add_argument("--cache-db", type=Path, default=Path("cache/api_responses.sqlite"))
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--max-tokens", type=int, default=6000)
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--variant-label", type=str, default=None)
    parser.add_argument("--output-stem", type=str, default=None)
    parser.add_argument("--table1-out", type=Path, default=None)
    parser.add_argument(
        "--seed-gemini-report",
        type=Path,
        default=Path("reports/full/phase1_baseline_gemini.json"),
    )
    parser.add_argument("--gpu-type", type=str, default="CPU-API")
    parser.add_argument("--mlflow", action="store_true")
    args = parser.parse_args()
    if args.concurrency < 1:
        raise ValueError("--concurrency must be >= 1")
    if args.max_tokens < 64:
        raise ValueError("--max-tokens must be >= 64")

    resolved_gpu = detect_runtime_gpu_label(args.gpu_type, fallback_cpu_label="CPU-API")
    manifest_path = (
        args.manifest if args.manifest.is_absolute() else repo_root / args.manifest
    )
    cache_db = args.cache_db if args.cache_db.is_absolute() else repo_root / args.cache_db
    records, dvc_hash = _load_labeled_records(manifest_path, args.limit)
    cache = IdempotentAPICache(cache_db)
    budget_guard = APIBudgetGuard(max_budget_usd=args.max_budget_usd)

    styles: list[bool] = (
        [False, True]
        if args.eval_style == "both"
        else [args.eval_style == "constrained"]
    )

    if args.dry_run:
        estimates = []
        total_est_usd = 0.0
        for is_constrained in styles:
            _, est = _evaluate_style(
                records=records,
                provider=args.provider,
                model=args.model,
                constrained=is_constrained,
                cache=cache,
                budget_guard=budget_guard,
                dry_run=True,
                gpu_type=resolved_gpu,
                concurrency=args.concurrency,
                max_tokens=args.max_tokens,
                max_model_len=args.max_model_len,
                repo_root=repo_root,
            )
            estimates.append(est)
            total_est_usd += float(est["est_cost_usd"])
        summary = {
            "dry_run": True,
            "provider": args.provider,
            "model": args.model,
            "manifest": str(manifest_path),
            "sample_size": len(records),
            "concurrency": args.concurrency,
            "max_tokens": args.max_tokens,
            "max_model_len": args.max_model_len,
            "max_budget_usd": args.max_budget_usd,
            "total_estimated_usd": round(total_est_usd, 6),
            "styles": estimates,
        }
        print(json.dumps(summary, indent=2))
        return

    results_by_style: dict[str, dict[str, Any]] = {}
    for is_constrained in styles:
        style_key = "constrained" if is_constrained else "unconstrained"
        agg, meta = _evaluate_style(
            records=records,
            provider=args.provider,
            model=args.model,
            constrained=is_constrained,
            cache=cache,
            budget_guard=budget_guard,
            dry_run=False,
            gpu_type=resolved_gpu,
            concurrency=args.concurrency,
            max_tokens=args.max_tokens,
            max_model_len=args.max_model_len,
            repo_root=repo_root,
        )
        assert agg is not None
        results_by_style[style_key] = {
            "metrics": agg.model_dump(mode="json"),
            "run_meta": meta,
        }

    prov = build_provenance(
        mode=args.mode,
        gpu_type=resolved_gpu,
        sample_size=len(records),
        dvc_data_hash=dvc_hash,
        repo_root=repo_root,
    )
    variant_label = args.variant_label or f"{args.provider}:{args.model}"
    report = BenchmarkReport(
        provenance=prov,
        metrics={
            "provider": args.provider,
            "model": args.model,
            "variant_label": variant_label,
            "styles": results_by_style,
        },
    )

    out_dir = repo_root / "reports" / ("smoke" if args.mode == "smoke" else "full")
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = args.output_stem or (
        f"eval_{args.provider}_{args.mode}"
        if args.mode == "smoke"
        else f"phase1_baseline_{args.provider}"
    )
    json_path = out_dir / f"{stem}.json"
    md_path = out_dir / f"{stem}.md"

    json_path.write_text(
        json.dumps(report.model_dump(mode="json"), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    md_text = _format_markdown_report(
        provider=args.provider,
        model=args.model,
        mode=args.mode,
        provenance=prov.model_dump(mode="json"),
        results_by_style=results_by_style,
    )
    md_path.write_text(md_text, encoding="utf-8")
    print(md_text)
    print(f"Saved reports: {json_path} and {md_path}")

    table1_out = (
        (args.table1_out if args.table1_out.is_absolute() else repo_root / args.table1_out)
        if args.table1_out is not None
        else None
    )
    seed_gemini = (
        args.seed_gemini_report
        if args.seed_gemini_report.is_absolute()
        else repo_root / args.seed_gemini_report
    )
    table1_md: Path | None = None
    if table1_out is not None:
        table1_md = upsert_table1_report(
            table1_json_path=table1_out,
            variant_label=variant_label,
            provider=args.provider,
            model=args.model,
            gpu_type=resolved_gpu,
            provenance=prov.model_dump(mode="json"),
            results_by_style=results_by_style,
            seed_gemini_report=seed_gemini,
        )
        print(f"Updated consolidated Table 1: {table1_out} and {table1_md}")

    if args.mlflow:
        import mlflow

        tracking_uri, used_local = resolve_mlflow_tracking_uri(repo_root)
        if used_local:
            print(
                f"[MLflow] DagsHub URI not configured; falling back to local store: {tracking_uri}"
            )
        mlflow.set_tracking_uri(tracking_uri)
        exp_name = (
            "findoc-vlm-phase3-table1"
            if table1_out is not None
            else "findoc-vlm-phase1-baseline"
        )
        mlflow.set_experiment(exp_name)
        with mlflow.start_run(run_name=f"{stem}-{args.mode}"):
            mlflow.log_params(
                {
                    "provider": args.provider,
                    "model": args.model,
                    "variant_label": variant_label,
                    "mode": args.mode,
                    "concurrency": args.concurrency,
                    "max_tokens": args.max_tokens,
                    "sample_size": len(records),
                    "git_commit": prov.git_commit,
                    "dvc_data_hash": dvc_hash[:16],
                    "image_dpi": IMAGE_DPI,
                    "vlm_max_pixels": VLM_MAX_PIXELS,
                }
            )
            for style_key, payload in results_by_style.items():
                for metric_name, val in payload["metrics"].items():
                    if isinstance(val, (int, float)):
                        mlflow.log_metric(f"{style_key}.{metric_name}", float(val))
            mlflow.log_artifact(str(json_path))
            mlflow.log_artifact(str(md_path))
            if table1_out is not None and table1_md is not None:
                mlflow.log_artifact(str(table1_out))
                mlflow.log_artifact(str(table1_md))


if __name__ == "__main__":
    main()
