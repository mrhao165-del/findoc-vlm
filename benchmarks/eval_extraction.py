"""Baseline #0 & Post-Training Extraction Evaluator CLI (Phase 1 & Phase 3 Table 1)."""

from __future__ import annotations

import argparse
import base64
import json
import os
import time
import warnings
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
from src.contracts.provenance import BenchmarkReport, build_provenance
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


def resolve_mlflow_tracking_uri(repo_root: Path) -> tuple[str, bool]:
    """Return `(tracking_uri, used_local_fallback)` respecting DagsHub or `./mlruns`."""
    raw = os.environ.get("MLFLOW_TRACKING_URI", "").strip()
    is_placeholder = not raw or "<username>" in raw
    if "dagshub.com" in raw and not (
        os.environ.get("MLFLOW_TRACKING_USERNAME", "").strip()
        and os.environ.get("MLFLOW_TRACKING_PASSWORD", "").strip()
    ):
        is_placeholder = True

    if is_placeholder:
        local_dir = (repo_root / "mlruns").resolve()
        local_dir.mkdir(parents=True, exist_ok=True)
        return local_dir.as_uri(), True
    return raw, False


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
    timeout_s: float = 60.0,
) -> tuple[str, int, int, float]:
    b64 = base64.b64encode(image_path.read_bytes()).decode("ascii")
    mime_type = "image/png" if image_path.suffix.lower() == ".png" else "image/jpeg"
    payload: dict[str, Any] = {
        "model": model,
        "temperature": 0.0,
        "max_tokens": 2048,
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
    t0 = time.perf_counter()
    with httpx.Client(timeout=timeout_s) as http:
        resp = http.post(endpoint, json=payload, headers=headers)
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
) -> tuple[AggregateEvalMetrics | None, dict[str, Any]]:
    style_name = "constrained" if constrained else "unconstrained"
    s_hash = schema_sha256(FinancialExtraction) if constrained else _UNCONSTRAINED_SCHEMA_TAG

    cached_count = 0
    for rec in records:
        img_hash = str(rec.get("image_sha256") or compute_file_sha256(Path(rec["image_path"])))
        key = compute_cache_key(
            model=f"{provider}:{model}",
            prompt=EXTRACTION_PROMPT,
            image_hash=img_hash,
            schema_hash=s_hash,
        )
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
            "hf_local execution requires GPU (run via notebooks/00_colab_baseline_eval.ipynb "
            "or serve with `--provider vllm`). Refusing CPU fallback."
        )

    vllm_url = os.environ.get("VLLM_BASE_URL", "http://127.0.0.1:8000/v1").strip()
    vllm_key = os.environ.get("VLLM_API_KEY", "not-needed").strip()

    per_sample: list[SampleEvalResult] = []
    gpu_seconds = 0.0
    style_hits = 0
    new_calls = 0
    marginal_spend = 0.0
    total_records = len(records)

    for idx, rec in enumerate(records, start=1):
        img_path = Path(rec["image_path"])
        if not img_path.exists():
            raise FileNotFoundError(f"Missing evaluation image: {img_path}")
        # Verify image pixel bounds parity before sending
        with Image.open(img_path) as im:
            px = im.width * im.height
            if px > VLM_MAX_PIXELS:
                raise ValueError(
                    f"Image {img_path} pixels={px} exceeds VLM_MAX_PIXELS={VLM_MAX_PIXELS} "
                    f"at IMAGE_DPI={IMAGE_DPI}"
                )
            if px < VLM_MIN_PIXELS:
                warnings.warn(
                    f"Image {img_path} pixels={px} below VLM_MIN_PIXELS={VLM_MIN_PIXELS} "
                    "(extreme aspect ratio crop); proceeding without OOM risk.",
                    stacklevel=2,
                )

        img_hash = str(rec.get("image_sha256") or compute_file_sha256(img_path))
        key = compute_cache_key(
            model=f"{provider}:{model}",
            prompt=EXTRACTION_PROMPT,
            image_hash=img_hash,
            schema_hash=s_hash,
        )
        cached = cache.get(key)
        if cached is not None:
            raw_text = cached.response_text
            p_tok = cached.prompt_tokens
            c_tok = cached.completion_tokens
            unit_cost_usd = cached.cost_usd
            latency_ms = 0.0
            style_hits += 1
        else:
            if provider == "gemini":
                est_single = _estimate_gemini_cost_usd(
                    model, _DEFAULT_EST_INPUT_TOKENS, _DEFAULT_EST_OUTPUT_TOKENS
                )
                budget_guard.assert_can_spend(est_single)
                raw_text, p_tok, c_tok, latency_ms = _call_gemini_single(
                    client=client, model=model, image_path=img_path, constrained=constrained
                )
                unit_cost_usd = _estimate_gemini_cost_usd(model, p_tok, c_tok)
                # Persist paid response BEFORE enforcing ceiling so completed calls are never lost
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
                )
                unit_cost_usd = 0.0
                gpu_seconds += latency_ms / 1000.0
                cache.put(
                    cache_key=key,
                    model=f"{provider}:{model}",
                    schema_hash=s_hash,
                    response_text=raw_text,
                    prompt_tokens=p_tok,
                    completion_tokens=c_tok,
                    cost_usd=unit_cost_usd,
                )
            new_calls += 1

        if idx % 20 == 0 or idx == total_records:
            print(
                f"[{style_name}] {idx}/{total_records} | hits={style_hits} new={new_calls} | "
                f"marginal=${marginal_spend:.4f} total=${budget_guard.spent_usd:.4f}",
                flush=True,
            )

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
        gpu_seconds_total=gpu_seconds if provider == "vllm" else 0.0,
    )
    meta = {
        "style": style_name,
        "gpu_type": gpu_type,
        "cache_hits": cached_count,
        "new_network_calls": new_calls,
        "marginal_spend_usd": round(marginal_spend, 6),
    }
    return agg, meta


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
    parser.add_argument("--gpu-type", type=str, default="CPU-API")
    parser.add_argument("--mlflow", action="store_true")
    args = parser.parse_args()

    records, dvc_hash = _load_labeled_records(args.manifest, args.limit)
    cache = IdempotentAPICache(args.cache_db)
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
                gpu_type=args.gpu_type,
            )
            estimates.append(est)
            total_est_usd += float(est["est_cost_usd"])
        summary = {
            "dry_run": True,
            "provider": args.provider,
            "model": args.model,
            "manifest": str(args.manifest),
            "sample_size": len(records),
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
            gpu_type=args.gpu_type,
        )
        assert agg is not None
        results_by_style[style_key] = {
            "metrics": agg.model_dump(mode="json"),
            "run_meta": meta,
        }

    prov = build_provenance(
        mode=args.mode,
        gpu_type=args.gpu_type,
        sample_size=len(records),
        dvc_data_hash=dvc_hash,
        repo_root=repo_root,
    )
    report = BenchmarkReport(
        provenance=prov,
        metrics={"provider": args.provider, "model": args.model, "styles": results_by_style},
    )

    out_dir = repo_root / "reports" / ("smoke" if args.mode == "smoke" else "full")
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = (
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

    if args.mlflow:
        import mlflow

        tracking_uri, used_local = resolve_mlflow_tracking_uri(repo_root)
        if used_local:
            print(
                f"[MLflow] DagsHub URI not configured; falling back to local store: {tracking_uri}"
            )
        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment("findoc-vlm-phase1-baseline")
        with mlflow.start_run(run_name=f"{args.provider}-{args.model}-{args.mode}"):
            mlflow.log_params(
                {
                    "provider": args.provider,
                    "model": args.model,
                    "mode": args.mode,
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


if __name__ == "__main__":
    main()
