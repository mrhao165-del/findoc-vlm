"""Controlled DPO pair miner from real Base/SFT VLM failures + optional Gemini teacher."""

from __future__ import annotations

import argparse
import base64
import json
import os
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Literal

import httpx
from dotenv import load_dotenv
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field

from benchmarks.eval_extraction import (
    EXTRACTION_PROMPT,
    GEMINI_PRICING_PER_1M,
    _call_gemini_single,
    _clamp_vllm_max_tokens,
    _estimate_gemini_cost_usd,
)
from src.contracts.accounting_verifier import AccountingCheckStatus, verify_accounting
from src.contracts.api_cache import (
    APIBudgetGuard,
    IdempotentAPICache,
    compute_bytes_sha256,
    compute_cache_key,
    compute_file_sha256,
)
from src.contracts.constants import DEFAULT_MAX_API_BUDGET_USD
from src.contracts.financial import FinancialExtraction, schema_sha256, vllm_response_format
from src.contracts.provenance import normalize_cross_platform_path
from src.data.group_split import compute_group_id
from src.eval.metrics import (
    SampleEvalResult,
    _normalize_period,
    evaluate_sample,
    parse_extraction_raw,
)
from src.training.common import (
    DEFAULT_L4_MAX_SEQ_LENGTH,
    DEFAULT_MAX_TARGET_TOKENS,
    QWEN25_VL_MODELS,
    QwenTokenCounter,
    TokenCounter,
    build_sft_records,
    resolve_image_path,
    serialize_compact_extraction,
)

DEFAULT_CANDIDATE_TAG = "dpo_candidate_unconstrained_v1"


class DpoPairRecord(BaseModel):
    """Strict provenance-tracked multimodal DPO preference pair."""

    model_config = ConfigDict(extra="forbid")

    pair_id: str = Field(..., min_length=1)
    record_id: str = Field(..., min_length=1)
    group_id: str = Field(..., min_length=1)
    doc_id: str = Field(..., min_length=1)
    image_path: str = Field(..., min_length=1)
    image_sha256: str = Field(..., min_length=1)
    prompt: str = Field(..., min_length=1)
    chosen_json: str = Field(..., min_length=1)
    rejected_json: str = Field(..., min_length=1)
    rejection_reasons: list[str] = Field(..., min_length=1)
    chosen_source: Literal["ground_truth", "gemini_teacher"]
    rejected_source_tag: str = Field(..., min_length=1)
    rejected_model: str = Field(..., min_length=1)
    rejected_style: Literal["unconstrained", "constrained"]
    rejected_field_f1: float
    rejected_teds_full: float


def _load_split_keys(manifest_path: Path) -> tuple[set[str], set[str], set[str]]:
    if not manifest_path.exists():
        raise FileNotFoundError(f"Split manifest not found for leakage check: {manifest_path}")
    obj = json.loads(manifest_path.read_text(encoding="utf-8"))
    recs: list[dict[str, Any]] = list(obj.get("records", []))
    groups = {compute_group_id(r) for r in recs}
    docs = {str(r["doc_id"]) for r in recs if r.get("doc_id")}
    hashes = {str(r["image_sha256"]) for r in recs if r.get("image_sha256")}
    return groups, docs, hashes


def assert_zero_test_leakage(
    items: list[dict[str, Any]],
    *,
    test_manifest_path: Path,
    val_manifest_path: Path | None = None,
) -> dict[str, int]:
    """Fail immediately if ANY training/DPO record overlaps `test` or `val` splits."""
    item_groups = {
        str(it.get("group_id") or compute_group_id(it))
        for it in items
    }
    item_docs = {str(it["doc_id"]) for it in items if it.get("doc_id")}
    item_hashes = {str(it["image_sha256"]) for it in items if it.get("image_sha256")}

    check_targets: list[tuple[str, Path]] = [("test", test_manifest_path)]
    if val_manifest_path is not None and val_manifest_path.exists():
        check_targets.append(("val", val_manifest_path))

    report: dict[str, int] = {"checked_items": len(items)}
    for name, mpath in check_targets:
        t_groups, t_docs, t_hashes = _load_split_keys(mpath)
        g_ov = sorted(item_groups & t_groups)
        d_ov = sorted(item_docs & t_docs)
        h_ov = sorted(item_hashes & t_hashes)
        report[f"{name}_group_overlap"] = len(g_ov)
        report[f"{name}_doc_overlap"] = len(d_ov)
        report[f"{name}_hash_overlap"] = len(h_ov)
        if g_ov or d_ov or h_ov:
            raise ValueError(
                f"DATA LEAKAGE detected against {name} manifest ({mpath}): "
                f"groups={g_ov[:5]}, docs={d_ov[:5]}, hashes={h_ov[:5]}"
            )
    return report


def classify_rejection_reasons(
    raw_output: str,
    gt_extraction: FinancialExtraction,
    *,
    gt_html: str | None = None,
    f1_threshold: float = 0.85,
    teds_threshold: float = 0.85,
) -> tuple[list[str], SampleEvalResult]:
    """Identify genuine failure modes (`raw_json_invalid`, `accounting_mismatch`, etc.)."""
    sample_res = evaluate_sample(
        record_id="mine_eval",
        raw_output=raw_output,
        gt_extraction=gt_extraction,
        gt_html=gt_html,
    )
    pred_model, raw_ok, _ = parse_extraction_raw(raw_output)
    reasons: list[str] = []

    if not raw_ok or pred_model is None:
        reasons.append("raw_json_invalid")
    if sample_res.pred_accounting_status == AccountingCheckStatus.MISMATCH:
        reasons.append("accounting_mismatch")
    if pred_model is not None:
        if pred_model.currency_unit != gt_extraction.currency_unit:
            reasons.append("currency_unit_error")
        gt_primary = _normalize_period(
            gt_extraction.primary_period_label or "",
            statement_type=gt_extraction.statement_type,
        )
        pred_primary = _normalize_period(
            pred_model.primary_period_label or "",
            statement_type=gt_extraction.statement_type,
        )
        gt_periods = {
            _normalize_period(it.period_label, statement_type=gt_extraction.statement_type)
            for it in gt_extraction.line_items
            if _normalize_period(it.period_label, statement_type=gt_extraction.statement_type)
        }
        pred_periods = {
            _normalize_period(it.period_label, statement_type=gt_extraction.statement_type)
            for it in pred_model.line_items
            if _normalize_period(it.period_label, statement_type=gt_extraction.statement_type)
        }
        primary_swap = bool(gt_primary and pred_primary and gt_primary != pred_primary)
        table_swap = bool(gt_periods and pred_periods and not pred_periods.issubset(gt_periods))
        if primary_swap or table_swap:
            reasons.append("period_column_swap")

    if sample_res.field_f1 < f1_threshold:
        reasons.append("low_field_f1")
    if sample_res.teds_full < teds_threshold:
        reasons.append("low_teds")
    return reasons, sample_res


def _call_vllm_candidate(
    *,
    base_url: str,
    api_key: str,
    model: str,
    image_path: Path,
    constrained: bool,
    temperature: float,
    max_tokens: int,
    http_client: httpx.Client | None = None,
) -> tuple[str, int, int]:
    b64 = base64.b64encode(image_path.read_bytes()).decode("ascii")
    mime_type = "image/png" if image_path.suffix.lower() == ".png" else "image/jpeg"
    payload: dict[str, Any] = {
        "model": model,
        "temperature": temperature,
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
        try:
            if http_client is not None:
                resp = http_client.post(endpoint, json=payload, headers=headers)
            else:
                with httpx.Client(timeout=httpx.Timeout(300.0, connect=30.0)) as owned_client:
                    resp = owned_client.post(endpoint, json=payload, headers=headers)
            resp.raise_for_status()
            data = resp.json()
            text = str(data["choices"][0]["message"]["content"] or "")
            usage = data.get("usage", {})
            return (
                text,
                int(usage.get("prompt_tokens", 0) or 0),
                int(usage.get("completion_tokens", 0) or 0),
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
    raise RuntimeError(f"vLLM candidate generation failed for {image_path}: {last_err}")


def _distill_gemini_teacher_records(
    *,
    unlabeled_records: list[dict[str, Any]],
    teacher_model: str,
    cache: IdempotentAPICache,
    budget_guard: APIBudgetGuard,
    token_counter: TokenCounter,
    max_target_tokens: int,
    max_seq_length: int,
    dry_run: bool,
    limit: int,
    repo_root: Path | None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Optionally distill unlabeled VN30 train PDF pages into accounting-clean chosen targets."""
    subset = unlabeled_records[:limit]
    s_hash = schema_sha256(FinancialExtraction)
    cached_cnt = 0
    for rec in subset:
        img_path = resolve_image_path(rec["image_path"], repo_root=repo_root)
        img_hash = str(rec.get("image_sha256") or compute_file_sha256(img_path))
        key = compute_cache_key(
            model=f"gemini:{teacher_model}",
            prompt=EXTRACTION_PROMPT,
            image_hash=img_hash,
            schema_hash=s_hash,
        )
        if cache.get(key) is not None:
            cached_cnt += 1

    in_rate, out_rate = GEMINI_PRICING_PER_1M.get(teacher_model, (1.25, 10.0))
    est = APIBudgetGuard.estimate_batch_cost(
        sample_count=len(subset),
        cached_count=cached_cnt,
        avg_input_tokens=1600,
        avg_output_tokens=600,
        input_usd_per_1m=in_rate,
        output_usd_per_1m=out_rate,
    )
    if dry_run or not subset:
        return [], {"teacher_model": teacher_model, **est}

    client: Any = None
    if cached_cnt < len(subset):
        api_key = os.environ.get("GEMINI_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError(
                "GEMINI_API_KEY missing for `--include-gemini-teacher`. Refusing silent fallback."
            )
        from google import genai

        client = genai.Client(api_key=api_key)

    kept: list[dict[str, Any]] = []
    rejected_teacher = 0
    for rec in subset:
        img_path = resolve_image_path(rec["image_path"], repo_root=repo_root)
        img_hash = str(rec.get("image_sha256") or compute_file_sha256(img_path))
        key = compute_cache_key(
            model=f"gemini:{teacher_model}",
            prompt=EXTRACTION_PROMPT,
            image_hash=img_hash,
            schema_hash=s_hash,
        )
        cached = cache.get(key)
        if cached is not None:
            raw_text = cached.response_text
        else:
            est_one = _estimate_gemini_cost_usd(teacher_model, 1600, 600)
            budget_guard.assert_can_spend(est_one)
            raw_text, p_tok, c_tok, _ = _call_gemini_single(
                client=client, model=teacher_model, image_path=img_path, constrained=True
            )
            cost = _estimate_gemini_cost_usd(teacher_model, p_tok, c_tok)
            cache.put(
                cache_key=key,
                model=f"gemini:{teacher_model}",
                schema_hash=s_hash,
                response_text=raw_text,
                prompt_tokens=p_tok,
                completion_tokens=c_tok,
                cost_usd=cost,
            )
            budget_guard.record_spend(cost)

        parsed, _, fenced_ok = parse_extraction_raw(raw_text)
        if not fenced_ok or parsed is None:
            rejected_teacher += 1
            continue
        acc = verify_accounting(parsed)
        if acc.status == AccountingCheckStatus.MISMATCH:
            rejected_teacher += 1
            continue
        chosen_json = serialize_compact_extraction(parsed)
        toks = token_counter.estimate_sample_tokens(img_path, EXTRACTION_PROMPT, chosen_json)
        if toks["target_tokens"] > max_target_tokens or toks["total_tokens"] > max_seq_length:
            rejected_teacher += 1
            continue

        kept.append(
            {
                "record_id": str(rec["record_id"]),
                "group_id": compute_group_id(rec),
                "doc_id": str(rec.get("doc_id") or rec["record_id"]),
                "image_path": normalize_cross_platform_path(rec["image_path"]).as_posix(),
                "resolved_image_path": str(img_path),
                "image_sha256": img_hash,
                "prompt": EXTRACTION_PROMPT,
                "target_json": chosen_json,
                "gt_extraction": parsed.model_dump(mode="json"),
                "gt_html": None,
                "chosen_source": "gemini_teacher",
            }
        )

    return kept, {
        "teacher_model": teacher_model,
        **est,
        "accepted_teacher_targets": len(kept),
        "rejected_teacher_targets": rejected_teacher,
    }


def _deduplicate_pairs(pairs: list[DpoPairRecord]) -> list[DpoPairRecord]:
    seen: dict[tuple[str, str], DpoPairRecord] = {}
    for p in pairs:
        rej_sha = compute_bytes_sha256(p.rejected_json.encode("utf-8"))
        k = (p.record_id, rej_sha)
        if k not in seen:
            seen[k] = p
    return sorted(seen.values(), key=lambda x: x.pair_id)


def _make_pair_id(record_id: str, tag: str, style: str, chosen: str, rejected: str) -> str:
    digest = compute_bytes_sha256(
        json.dumps([record_id, tag, style, chosen, rejected]).encode("utf-8")
    )
    return f"{record_id}::{tag}::{style}::{digest[:12]}"


def main() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    load_dotenv(repo_root / ".env", override=False)

    parser = argparse.ArgumentParser(description="Mine controlled multimodal DPO pairs.")
    parser.add_argument("--mode", choices=["smoke", "full"], default="smoke")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--train-manifest", type=Path, default=Path("data/processed/splits/train_manifest.json")
    )
    parser.add_argument(
        "--val-manifest", type=Path, default=Path("data/processed/splits/val_manifest.json")
    )
    parser.add_argument(
        "--test-manifest", type=Path, default=Path("data/processed/splits/test_manifest.json")
    )
    parser.add_argument(
        "--vllm-url",
        type=str,
        default=os.environ.get("VLLM_BASE_URL", "http://127.0.0.1:8000/v1"),
    )
    parser.add_argument(
        "--vllm-api-key",
        type=str,
        default=os.environ.get("VLLM_API_KEY", "not-needed"),
    )
    parser.add_argument("--vllm-model", type=str, default=QWEN25_VL_MODELS["3b"])
    parser.add_argument(
        "--candidate-mode", choices=["both", "unconstrained", "constrained"], default="both"
    )
    parser.add_argument("--temperatures", type=str, default="0.3,0.7")
    parser.add_argument("--source-tag", type=str, default="base")
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--max-target-tokens", type=int, default=DEFAULT_MAX_TARGET_TOKENS)
    parser.add_argument("--max-seq-length", type=int, default=DEFAULT_L4_MAX_SEQ_LENGTH)
    parser.add_argument("--tokenizer-repo", type=str, default=QWEN25_VL_MODELS["3b"])
    parser.add_argument("--cache-db", type=Path, default=Path("cache/api_responses.sqlite"))
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--append", action="store_true")
    parser.add_argument("--include-gemini-teacher", action="store_true")
    parser.add_argument("--teacher-model", type=str, default="gemini-2.5-flash")
    parser.add_argument("--teacher-limit", type=int, default=150)
    parser.add_argument(
        "--max-budget-usd",
        type=float,
        default=float(os.environ.get("MAX_API_BUDGET_USD", DEFAULT_MAX_API_BUDGET_USD)),
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    out_path = args.output or Path(f"data/processed/dpo_pairs_{args.mode}.jsonl")
    if not out_path.is_absolute():
        out_path = repo_root / out_path
    cache_db = args.cache_db if args.cache_db.is_absolute() else repo_root / args.cache_db
    train_manifest_path = (
        args.train_manifest
        if args.train_manifest.is_absolute()
        else repo_root / args.train_manifest
    )
    test_manifest_path = (
        args.test_manifest if args.test_manifest.is_absolute() else repo_root / args.test_manifest
    )
    val_manifest_path = (
        args.val_manifest if args.val_manifest.is_absolute() else repo_root / args.val_manifest
    )

    effective_limit = (
        args.limit if args.limit is not None else (20 if args.mode == "smoke" else None)
    )
    token_counter: TokenCounter = QwenTokenCounter(tokenizer_source=args.tokenizer_repo)
    sft_candidates, filter_stats = build_sft_records(
        train_manifest_path,
        token_counter=token_counter,
        max_target_tokens=args.max_target_tokens,
        max_seq_length=args.max_seq_length,
        exclude_gt_mismatch=True,
        limit=effective_limit,
        repo_root=repo_root,
    )
    raw_train = json.loads(train_manifest_path.read_text(encoding="utf-8")).get("records", [])
    raw_by_id = {str(r["record_id"]): r for r in raw_train}
    for cand in sft_candidates:
        orig = raw_by_id[cand["record_id"]]
        cand["gt_extraction"] = orig["gt_extraction"]
        cand["gt_html"] = orig.get("gt_html")
        cand["chosen_source"] = "ground_truth"

    leakage_report = assert_zero_test_leakage(
        sft_candidates,
        test_manifest_path=test_manifest_path,
        val_manifest_path=val_manifest_path,
    )

    cache = IdempotentAPICache(cache_db)
    budget_guard = APIBudgetGuard(max_budget_usd=args.max_budget_usd)

    teacher_info: dict[str, Any] = {"enabled": False, "est_cost_usd": 0.0}
    if args.include_gemini_teacher:
        unlabeled = [r for r in raw_train if r.get("gt_extraction") is None]
        if unlabeled:
            assert_zero_test_leakage(
                unlabeled[: args.teacher_limit],
                test_manifest_path=test_manifest_path,
                val_manifest_path=val_manifest_path,
            )
        t_cands, t_meta = _distill_gemini_teacher_records(
            unlabeled_records=unlabeled,
            teacher_model=args.teacher_model,
            cache=cache,
            budget_guard=budget_guard,
            token_counter=token_counter,
            max_target_tokens=args.max_target_tokens,
            max_seq_length=args.max_seq_length,
            dry_run=args.dry_run,
            limit=args.teacher_limit,
            repo_root=repo_root,
        )
        sft_candidates.extend(t_cands)
        teacher_info = {"enabled": True, **t_meta}

    if args.dry_run:
        summary = {
            "dry_run": True,
            "mode": args.mode,
            "source_tag": args.source_tag,
            "vllm_model": args.vllm_model,
            "candidate_mode": args.candidate_mode,
            "eligible_labeled_records": len(sft_candidates),
            "filter_stats": filter_stats,
            "leakage_report": leakage_report,
            "teacher_distillation": teacher_info,
            "estimated_api_cost_usd": teacher_info.get("est_cost_usd", 0.0),
            "output_path": str(out_path),
        }
        print(json.dumps(summary, indent=2))
        return

    temps = [float(x.strip()) for x in args.temperatures.split(",") if x.strip()]
    if not temps:
        temps = [0.3, 0.7]
    passes: list[tuple[bool, float]] = []
    if args.candidate_mode in ("both", "unconstrained"):
        passes.append((False, temps[0]))
    if args.candidate_mode in ("both", "constrained"):
        passes.append((True, temps[-1]))

    new_pairs: list[DpoPairRecord] = []
    reason_counts: Counter[str] = Counter()

    limits = httpx.Limits(
        max_connections=args.concurrency + 4,
        max_keepalive_connections=args.concurrency + 2,
    )
    cand_dims: dict[str, tuple[int, int]] = {}
    for cand in sft_candidates:
        with Image.open(cand["resolved_image_path"]) as im:
            cand_dims[cand["record_id"]] = (int(im.size[0]), int(im.size[1]))

    with httpx.Client(timeout=httpx.Timeout(300.0, connect=30.0), limits=limits) as http_pool:
        for constrained, temp in passes:
            style_label: Literal["unconstrained", "constrained"] = (
                "constrained" if constrained else "unconstrained"
            )
            s_hash = (
                schema_sha256(FinancialExtraction)
                if constrained
                else f"{DEFAULT_CANDIDATE_TAG}_t{temp}"
            )
            pending: list[tuple[dict[str, Any], Path, str]] = []
            raw_outputs: dict[str, str] = {}
            for cand in sft_candidates:
                img_path = Path(cand["resolved_image_path"])
                img_hash = cand["image_sha256"] or compute_file_sha256(img_path)
                ckey = compute_cache_key(
                    model=f"vllm:{args.vllm_model}:{args.source_tag}:t{temp}",
                    prompt=EXTRACTION_PROMPT,
                    image_hash=img_hash,
                    schema_hash=s_hash,
                )
                cached = cache.get(ckey)
                if cached is not None:
                    raw_outputs[cand["record_id"]] = cached.response_text
                else:
                    pending.append((cand, img_path, ckey))

            if pending:
                with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
                    fut_map = {
                        pool.submit(
                            _call_vllm_candidate,
                            base_url=args.vllm_url,
                            api_key=args.vllm_api_key,
                            model=args.vllm_model,
                            image_path=img_path,
                            constrained=constrained,
                            temperature=temp,
                            max_tokens=_clamp_vllm_max_tokens(
                                args.max_tokens,
                                img_width=cand_dims[cand["record_id"]][0],
                                img_height=cand_dims[cand["record_id"]][1],
                                max_model_len=args.max_model_len,
                            ),
                            http_client=http_pool,
                        ): (cand["record_id"], ckey)
                        for cand, img_path, ckey in pending
                    }
                    for done_idx, fut in enumerate(as_completed(fut_map), start=1):
                        rec_id, ckey = fut_map[fut]
                        raw_text, p_tok, c_tok = fut.result()
                        cache.put(
                            cache_key=ckey,
                            model=f"vllm:{args.vllm_model}:{args.source_tag}:t{temp}",
                            schema_hash=s_hash,
                            response_text=raw_text,
                            prompt_tokens=p_tok,
                            completion_tokens=c_tok,
                            cost_usd=0.0,
                        )
                        raw_outputs[rec_id] = raw_text
                        if done_idx % 50 == 0 or done_idx == len(pending):
                            print(
                                f"[DPO Mine {args.source_tag}/{style_label} t={temp}] "
                                f"{done_idx}/{len(pending)}",
                                flush=True,
                            )

            for cand in sft_candidates:
                raw_out = raw_outputs.get(cand["record_id"], "").strip()
                if not raw_out or raw_out == cand["target_json"]:
                    continue
                rej_toks = token_counter.estimate_sample_tokens(
                    Path(cand["resolved_image_path"]),
                    cand["prompt"],
                    raw_out,
                )
                if (
                    rej_toks["target_tokens"] > args.max_target_tokens
                    or rej_toks["total_tokens"] > args.max_seq_length
                ):
                    continue
                gt_ext = FinancialExtraction.model_validate(cand["gt_extraction"])
                reasons, eval_res = classify_rejection_reasons(
                    raw_out,
                    gt_ext,
                    gt_html=cand.get("gt_html"),
                )
                if not reasons:
                    continue
                for r in reasons:
                    reason_counts[r] += 1
                pair_id = _make_pair_id(
                    cand["record_id"],
                    args.source_tag,
                    style_label,
                    cand["target_json"],
                    raw_out,
                )
                new_pairs.append(
                    DpoPairRecord(
                        pair_id=pair_id,
                        record_id=cand["record_id"],
                        group_id=cand["group_id"],
                        doc_id=cand["doc_id"],
                        image_path=cand["image_path"],
                        image_sha256=cand["image_sha256"],
                        prompt=cand["prompt"],
                        chosen_json=cand["target_json"],
                        rejected_json=raw_out,
                        rejection_reasons=reasons,
                        chosen_source=cand["chosen_source"],
                        rejected_source_tag=args.source_tag,
                        rejected_model=args.vllm_model,
                        rejected_style=style_label,
                        rejected_field_f1=eval_res.field_f1,
                        rejected_teds_full=eval_res.teds_full,
                    )
                )

    combined: list[DpoPairRecord] = []
    if args.append and out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                combined.append(DpoPairRecord.model_validate_json(line))
    combined.extend(new_pairs)
    deduped = _deduplicate_pairs(combined)

    # Final leakage barrier before writing preference dataset to disk
    assert_zero_test_leakage(
        [p.model_dump(mode="json") for p in deduped],
        test_manifest_path=test_manifest_path,
        val_manifest_path=val_manifest_path,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = out_path.with_suffix(".jsonl.tmp")
    tmp_out.write_text(
        "".join(p.model_dump_json() + "\n" for p in deduped),
        encoding="utf-8",
    )
    os.replace(tmp_out, out_path)

    summary_out = {
        "mode": args.mode,
        "source_tag": args.source_tag,
        "vllm_model": args.vllm_model,
        "candidate_mode": args.candidate_mode,
        "candidates_scanned": len(sft_candidates),
        "new_pairs_mined": len(new_pairs),
        "total_pairs_saved": len(deduped),
        "rejection_reason_counts": dict(reason_counts),
        "leakage_report": leakage_report,
        "output_path": str(out_path),
    }
    summary_path = out_path.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary_out, indent=2), encoding="utf-8")
    print(json.dumps(summary_out, indent=2))


if __name__ == "__main__":
    main()
