"""Comprehensive Phase 3 unit & contract tests (pixel locks, GPU guards, loss mask, DPO, vLLM)."""

from __future__ import annotations

import ast
import asyncio
import json
import sys
import time
from pathlib import Path
from typing import Any

import httpx
import pytest
from PIL import Image

from benchmarks import bench_vllm, eval_extraction
from src.contracts.api_cache import APIBudgetGuard, IdempotentAPICache, compute_file_sha256
from src.contracts.constants import IMAGE_DPI, VLM_MAX_PIXELS, VLM_MIN_PIXELS
from src.contracts.financial import (
    CurrencyUnit,
    FinancialExtraction,
    FinancialLineItem,
    ReportedTotals,
    StatementType,
)
from src.contracts.provenance import (
    _is_non_report_dirty_line,
    normalize_cross_platform_path,
    resolve_mlflow_tracking_uri,
)
from src.data.image_utils import smart_resize_for_vlm
from src.data.mine_dpo_pairs import (
    DpoPairRecord,
    _deduplicate_pairs,
    assert_zero_test_leakage,
    classify_rejection_reasons,
)
from src.training import merge_and_quantize, train_dpo, train_sft
from src.training.common import (
    FP8_VISION_SAFE_IGNORE,
    build_sft_records,
    lock_processor_pixel_bounds,
    resolve_training_gpu_config,
)


class _DummyTokenCounter:
    def count_text_tokens(self, text: str) -> int:
        return max(1, len(text) // 4)

    def estimate_visual_tokens(self, image_path: Path) -> int:
        with Image.open(image_path) as im:
            w, h = int(im.size[0]), int(im.size[1])
        assert w * h <= VLM_MAX_PIXELS
        return int(max(1, ((w + 27) // 28) * ((h + 27) // 28)))

    def estimate_sample_tokens(
        self, image_path: Path, prompt: str, target_text: str
    ) -> dict[str, int]:
        p = self.count_text_tokens(prompt)
        v = self.estimate_visual_tokens(image_path)
        t = self.count_text_tokens(target_text)
        return {
            "prompt_tokens": p,
            "visual_tokens": v,
            "target_tokens": t,
            "total_tokens": p + v + t + 48,
        }


def _sample_verified_extraction(
    *, extra_items: int = 1, ticker: str = "VNM", year: int = 2024
) -> FinancialExtraction:
    items = [
        FinancialLineItem(
            code=str(100 + i),
            label_vi=f"Chỉ tiêu tài chính chi tiết dòng {i}",
            period_label=f"31/12/{year}",
            value=1_000_000.0 + i,
        )
        for i in range(extra_items)
    ]
    return FinancialExtraction(
        company_ticker=ticker,
        fiscal_year=year,
        fiscal_period="FY",
        primary_period_label=f"31/12/{year}",
        statement_type=StatementType.BALANCE_SHEET,
        currency_unit=CurrencyUnit.MILLION_VND,
        line_items=items,
        reported_totals=ReportedTotals(
            total_assets=1_000_000.0,
            total_liabilities_and_equity=1_000_000.0,
        ),
    )


def _sample_mismatch_extraction() -> FinancialExtraction:
    return FinancialExtraction(
        company_ticker="HPG",
        fiscal_year=2024,
        primary_period_label="31/12/2024",
        statement_type=StatementType.BALANCE_SHEET,
        currency_unit=CurrencyUnit.MILLION_VND,
        line_items=[],
        reported_totals=ReportedTotals(
            total_assets=1_000_000.0,
            total_liabilities_and_equity=500_000.0,
        ),
    )


def test_pixel_parity_vllm_serve_cmd_and_gpu_precision_guards() -> None:
    cmd = bench_vllm.build_vllm_serve_cmd("Qwen/Qwen2.5-VL-7B-Instruct")
    assert "--host" in cmd and "127.0.0.1" in cmd
    assert "--max-num-seqs" in cmd and "32" in cmd
    assert "--gpu-memory-utilization" in cmd and "0.90" in cmd
    mm_idx = cmd.index("--mm-processor-kwargs") + 1
    assert json.loads(cmd[mm_idx]) == {"min_pixels": VLM_MIN_PIXELS, "max_pixels": VLM_MAX_PIXELS}
    lim_idx = cmd.index("--limit-mm-per-prompt") + 1
    assert json.loads(cmd[lim_idx]) == {"image": 1}
    assert IMAGE_DPI == 150

    # Local RTX 3050 4 GB must fail fast
    with pytest.raises(RuntimeError, match="4.00 GiB"):
        resolve_training_gpu_config(device_probe=("NVIDIA GeForce RTX 3050 Laptop", 4.0, 8, 6))

    # T4 Turing (cc 7.5): enforces float16, rejects bfloat16 and fp8
    t4_cfg = resolve_training_gpu_config(device_probe=("Tesla T4", 15.0, 7, 5))
    assert t4_cfg.dtype == "float16"
    assert t4_cfg.fp16 is True
    assert t4_cfg.bf16 is False
    assert t4_cfg.supports_fp8 is False
    with pytest.raises(ValueError, match="bfloat16"):
        resolve_training_gpu_config(
            requested_dtype="bfloat16", device_probe=("Tesla T4", 15.0, 7, 5)
        )
    with pytest.raises(ValueError, match="FP8"):
        resolve_training_gpu_config(
            requested_quant="fp8", device_probe=("Tesla T4", 15.0, 7, 5)
        )

    # A100 Ampere (cc 8.0): allows bfloat16 & awq, rejects native fp8
    a100_cfg = resolve_training_gpu_config(
        requested_quant="awq", device_probe=("NVIDIA A100-SXM4", 40.0, 8, 0)
    )
    assert a100_cfg.bf16 is True
    assert a100_cfg.supports_fp8 is False
    with pytest.raises(ValueError, match="FP8"):
        resolve_training_gpu_config(
            requested_quant="fp8", device_probe=("NVIDIA A100-SXM4", 40.0, 8, 0)
        )

    # L4 Ada (cc 8.9): allows bfloat16 and FP8
    l4_cfg = resolve_training_gpu_config(
        requested_quant="fp8", device_probe=("NVIDIA L4", 24.0, 8, 9)
    )
    assert l4_cfg.bf16 is True
    assert l4_cfg.supports_fp8 is True


def test_build_sft_records_filters_tokens_and_mismatch_without_truncation(tmp_path: Path) -> None:
    img_path = tmp_path / "img.png"
    smart_resize_for_vlm(Image.new("RGB", (600, 400))).save(img_path)
    img_sha = compute_file_sha256(img_path)

    short_gt = _sample_verified_extraction(extra_items=1, ticker="VNM")
    long_gt = _sample_verified_extraction(extra_items=120, ticker="FPT")
    mismatch_gt = _sample_mismatch_extraction()

    manifest = tmp_path / "train_manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "manifest_sha256": "abc123",
                "records": [
                    {
                        "record_id": "ok_short",
                        "company_ticker": "VNM",
                        "doc_id": "VNM_2024",
                        "image_path": str(img_path).replace("/", "\\"),
                        "image_sha256": img_sha,
                        "gt_extraction": short_gt.model_dump(mode="json"),
                    },
                    {
                        "record_id": "skip_mismatch",
                        "company_ticker": "HPG",
                        "doc_id": "HPG_2024",
                        "image_path": str(img_path),
                        "image_sha256": img_sha,
                        "gt_extraction": mismatch_gt.model_dump(mode="json"),
                    },
                    {
                        "record_id": "skip_long",
                        "company_ticker": "FPT",
                        "doc_id": "FPT_2024",
                        "image_path": str(img_path),
                        "image_sha256": img_sha,
                        "gt_extraction": long_gt.model_dump(mode="json"),
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    kept, stats = build_sft_records(
        manifest,
        token_counter=_DummyTokenCounter(),
        max_target_tokens=500,
        max_seq_length=2000,
        exclude_gt_mismatch=True,
    )
    assert len(kept) == 1
    assert kept[0]["record_id"] == "ok_short"
    assert kept[0]["group_id"] == "ticker:VNM"
    assert stats["skipped_gt_mismatch"] == 1
    assert stats["skipped_over_target_tokens"] == 1
    # Verify target JSON parses cleanly and was NOT truncated
    parsed = FinancialExtraction.model_validate_json(kept[0]["target_json"])
    assert parsed.company_ticker == "VNM"


def test_verify_assistant_only_loss_mask_blocks_prompt_and_vision_leak() -> None:
    class _FakeTokenizer:
        vocab = {
            "<|vision_start|>": 900,
            "<|image_pad|>": 901,
            "<|vision_end|>": 902,
            10: "Vietnamese financial document extraction engine",
            11: "user prompt",
            12: "<|im_start|>assistant\n",
            20: '{"company_ticker":"VNM"}',
        }

        def convert_tokens_to_ids(self, tok: str) -> int:
            mapping = {"<|vision_start|>": 900, "<|image_pad|>": 901, "<|vision_end|>": 902}
            return mapping.get(tok, -1)

        def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
            _ = skip_special_tokens
            return " ".join(str(self.vocab.get(i, str(i))) for i in ids)

    tok = _FakeTokenizer()
    good_batch = {
        "input_ids": [[10, 900, 901, 902, 11, 12, 20]],
        "labels": [[-100, -100, -100, -100, -100, -100, 20]],
    }
    res = train_sft.verify_assistant_only_loss_mask(good_batch, tok)
    assert res["masked_tokens"] == 6
    assert res["supervised_tokens"] == 1

    # Leak vision token into loss
    bad_vision = {
        "input_ids": [[10, 900, 901, 902, 11, 12, 20]],
        "labels": [[-100, -100, 901, -100, -100, -100, 20]],
    }
    with pytest.raises(AssertionError, match="Vision placeholder token"):
        train_sft.verify_assistant_only_loss_mask(bad_vision, tok)

    # Leak prompt into supervised loss
    bad_prompt = {
        "input_ids": [[10, 900, 901, 902, 11, 12, 10]],
        "labels": [[-100, -100, -100, -100, -100, -100, 10]],
    }
    with pytest.raises(AssertionError, match="Prompt text leaked"):
        train_sft.verify_assistant_only_loss_mask(bad_prompt, tok)

    # Misaligned label != input_id must also fail fast
    bad_align = {
        "input_ids": [[10, 900, 901, 902, 11, 12, 20]],
        "labels": [[-100, -100, -100, -100, -100, -100, 10]],
    }
    with pytest.raises(AssertionError, match="Misaligned supervised label"):
        train_sft.verify_assistant_only_loss_mask(bad_align, tok)

    # Zero supervised tokens
    all_masked = {
        "input_ids": [[10, 900, 901, 902]],
        "labels": [[-100, -100, -100, -100]],
    }
    with pytest.raises(AssertionError, match="ZERO supervised tokens"):
        train_sft.verify_assistant_only_loss_mask(all_masked, tok)


def test_fp8_vision_ignore_and_quantized_export_verification(tmp_path: Path) -> None:
    recipe = merge_and_quantize.build_fp8_quant_recipe_spec()
    assert recipe["scheme"] == "FP8_DYNAMIC"
    assert "lm_head" in recipe["ignore"]
    assert any("visual" in pat for pat in FP8_VISION_SAFE_IGNORE)

    src_dir = tmp_path / "merged"
    out_dir = tmp_path / "quantized"
    src_dir.mkdir()
    out_dir.mkdir()

    (src_dir / "config.json").write_text(
        '{"architectures":["Qwen2_5_VLForConditionalGeneration"]}'
    )
    (src_dir / "preprocessor_config.json").write_text(
        '{"image_processor_type":"Qwen2VLImageProcessor"}'
    )
    (src_dir / "tokenizer_config.json").write_text(
        '{"chat_template":"{% for m in messages %}{% endfor %}"}'
    )
    (src_dir / "tokenizer.json").write_text('{"version":"1.0"}')

    (out_dir / "config.json").write_text(
        '{"quantization_config":{"quant_method":"compressed-tensors"}}'
    )
    (out_dir / "model.safetensors").write_bytes(b"stub-weights")

    # Missing processor files -> must fail BEFORE copy
    with pytest.raises(RuntimeError, match="missing required files"):
        merge_and_quantize.verify_quantized_export_dir(out_dir, expect_quantized=True)

    copied = merge_and_quantize.ensure_processor_files(out_dir, src_dir)
    assert "preprocessor_config.json" in copied
    info = merge_and_quantize.verify_quantized_export_dir(out_dir, expect_quantized=True)
    assert info["has_quantization_config"] is True
    assert info["has_chat_template"] is True

    # Missing quantization_config when expect_quantized=True -> fail
    (out_dir / "config.json").write_text('{"architectures":["Qwen2_5_VLForConditionalGeneration"]}')
    with pytest.raises(RuntimeError, match="quantization_config"):
        merge_and_quantize.verify_quantized_export_dir(out_dir, expect_quantized=True)


def test_dpo_leakage_classifier_and_dedup(tmp_path: Path) -> None:
    gt = _sample_verified_extraction(extra_items=1, ticker="VNM", year=2024)
    test_manifest = tmp_path / "test_manifest.json"
    test_manifest.write_text(
        json.dumps(
            {
                "records": [
                    {
                        "record_id": "t1",
                        "company_ticker": "VCB",
                        "doc_id": "VCB_2024",
                        "image_sha256": "hash_test_vcb",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="DATA LEAKAGE"):
        assert_zero_test_leakage(
            [{"record_id": "leak1", "company_ticker": "VCB", "doc_id": "X", "image_sha256": "Y"}],
            test_manifest_path=test_manifest,
        )
    with pytest.raises(ValueError, match="DATA LEAKAGE"):
        assert_zero_test_leakage(
            [
                {
                    "record_id": "leak2",
                    "company_ticker": "VNM",
                    "doc_id": "VNM_2024",
                    "image_sha256": "hash_test_vcb",
                }
            ],
            test_manifest_path=test_manifest,
        )

    assert_zero_test_leakage(
        [
            {
                "record_id": "clean1",
                "company_ticker": "VNM",
                "doc_id": "VNM_2024",
                "image_sha256": "clean_hash",
            }
        ],
        test_manifest_path=test_manifest,
    )

    # Detect failure reasons: markdown fence + accounting mismatch + currency error + period swap
    fenced_bad = json.dumps(
        {
            "company_ticker": "VNM",
            "fiscal_year": 2024,
            "primary_period_label": "31/12/2023",
            "statement_type": "balance_sheet",
            "currency_unit": "VND",
            "line_items": [
                {
                    "code": "100",
                    "label_vi": "Chỉ tiêu tài chính chi tiết dòng 0",
                    "period_label": "31/12/2023",
                    "value": 999.0,
                }
            ],
            "reported_totals": {
                "total_assets": 1_000_000.0,
                "total_liabilities_and_equity": 200_000.0,
            },
        }
    )
    reasons, _ = classify_rejection_reasons("```json\n" + fenced_bad + "\n```", gt)
    assert "raw_json_invalid" in reasons
    assert "accounting_mismatch" in reasons
    assert "currency_unit_error" in reasons
    assert "period_column_swap" in reasons
    assert "low_field_f1" in reasons

    p1 = DpoPairRecord(
        pair_id="p1",
        record_id="r1",
        group_id="ticker:VNM",
        doc_id="VNM_2024",
        image_path="a.png",
        image_sha256="sha",
        prompt="p",
        chosen_json="{}",
        rejected_json='{"bad":1}',
        rejection_reasons=["raw_json_invalid"],
        chosen_source="ground_truth",
        rejected_source_tag="base",
        rejected_model="m1",
        rejected_style="unconstrained",
        rejected_field_f1=0.0,
        rejected_teds_full=0.0,
    )
    p2 = p1.model_copy(update={"pair_id": "p2", "rejected_source_tag": "sft"})
    assert len(_deduplicate_pairs([p1, p2])) == 1


def test_eval_extraction_concurrency_wallclock_and_table1_upsert(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    img_path = tmp_path / "img.png"
    smart_resize_for_vlm(Image.new("RGB", (600, 400))).save(img_path)
    img_sha = compute_file_sha256(img_path)

    # Test cross-platform normalization helper
    assert normalize_cross_platform_path(r"data\interim\foo.png") == Path("data/interim/foo.png")

    gt = _sample_verified_extraction(extra_items=1, ticker="VNM")
    recs = [
        {
            "record_id": f"rec_{i}",
            "image_path": str(img_path),
            "image_sha256": img_sha,
            "gt_extraction": gt.model_dump(mode="json"),
        }
        for i in range(4)
    ]

    def _slow_vllm(**kwargs: Any) -> tuple[str, int, int, float]:
        assert kwargs.get("max_tokens") == 4096
        time.sleep(0.15)
        return gt.model_dump_json(), 100, 50, 150.0

    monkeypatch.setattr(eval_extraction, "_call_vllm_single", _slow_vllm)
    cache = IdempotentAPICache(tmp_path / "cache.sqlite")
    agg, meta = eval_extraction._evaluate_style(
        records=recs,
        provider="vllm",
        model="Qwen/Qwen2.5-VL-3B-Instruct",
        constrained=True,
        cache=cache,
        budget_guard=APIBudgetGuard(max_budget_usd=3.0),
        dry_run=False,
        gpu_type="Colab-L4-24GB",
        concurrency=4,
        max_tokens=4096,
    )
    assert agg is not None
    assert agg.field_f1 == pytest.approx(1.0)
    assert meta["concurrency"] == 4
    # Wall-clock concurrent 4x150ms should stay well below sequential 600ms
    assert meta["wall_clock_seconds"] < 0.50

    gem_rep = tmp_path / "gemini.json"
    gem_rep.write_text(
        json.dumps(
            {
                "provenance": {"gpu_type": "CPU-API"},
                "metrics": {
                    "provider": "gemini",
                    "model": "gemini-3.5-flash-lite",
                    "styles": {
                        "unconstrained": {"metrics": {"unconstrained_json_validity_rate": 0.99}},
                        "constrained": {
                            "metrics": {
                                "field_f1": 0.448,
                                "mean_teds_full": 0.7745,
                                "mean_teds_struct": 0.8267,
                                "accounting_verified_rate": 1.0,
                                "accounting_verified_count": 13,
                                "accounting_applicable_count": 13,
                                "cost_per_1k_pages_usd": 0.8784,
                            }
                        },
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    t1_json = tmp_path / "table1.json"
    md_out = eval_extraction.upsert_table1_report(
        table1_json_path=t1_json,
        variant_label="Base Qwen2.5-VL-3B-Instruct",
        provider="vllm",
        model="Qwen/Qwen2.5-VL-3B-Instruct",
        gpu_type="Colab-L4-24GB",
        provenance={
            "git_commit": "abc",
            "git_dirty": False,
            "dvc_data_hash": "e103ec7e",
            "mode": "full",
            "sample_size": 210,
            "image_dpi": 150,
            "vlm_min_pixels": VLM_MIN_PIXELS,
            "vlm_max_pixels": VLM_MAX_PIXELS,
            "timestamp_utc": "2026-12-14T00:00:00Z",
        },
        results_by_style={"constrained": {"metrics": agg.model_dump(mode="json")}},
        seed_gemini_report=gem_rep,
    )
    t1_obj = json.loads(t1_json.read_text(encoding="utf-8"))
    assert "Frontier API (gemini-3.5-flash-lite)" in t1_obj["metrics"]["variants"]
    assert "Base Qwen2.5-VL-3B-Instruct" in t1_obj["metrics"]["variants"]
    assert "Base Qwen2.5-VL-3B-Instruct" in md_out.read_text(encoding="utf-8")


def test_bench_vllm_localhost_guard_sse_streaming_and_nvidia_smi(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert bench_vllm.validate_localhost_url("http://127.0.0.1:8000/v1") == "http://127.0.0.1:8000/v1"
    with pytest.raises(ValueError, match="non-localhost URL"):
        bench_vllm.validate_localhost_url("https://random-tunnel.trycloudflare.com/v1")
    assert bench_vllm.validate_localhost_url(
        "https://random-tunnel.trycloudflare.com/v1", allow_remote=True
    ).startswith("https://")

    assert bench_vllm.parse_sse_chunk_line("data: [DONE]") == ("", None)
    assert bench_vllm.parse_sse_chunk_line(
        'data: {"choices":[{"delta":{"content":"hello"}}]}'
    ) == ("hello", None)
    assert bench_vllm.parse_sse_chunk_line(
        'data: {"choices":[],"usage":{"completion_tokens":12}}'
    ) == ("", 12)
    assert bench_vllm.parse_nvidia_smi_mem_mib("11420\n11850\n") == pytest.approx(11850.0)

    # Test real asyncio SSE streaming loop against httpx.MockTransport
    sse_body = (
        b'data: {"choices":[{"delta":{"content":"{\\"a\\":"}}]}\n\n'
        b'data: {"choices":[{"delta":{"content":"1}"}}]}\n\n'
        b'data: {"choices":[],"usage":{"completion_tokens":5}}\n\n'
        b"data: [DONE]\n\n"
    )

    def _mock_handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "http://127.0.0.1:8000/v1/chat/completions"
        return httpx.Response(200, content=sse_body, headers={"content-type": "text/event-stream"})

    transport = httpx.MockTransport(_mock_handler)

    async def _run_stream_test() -> dict[str, float]:
        async with httpx.AsyncClient(transport=transport) as client:
            return await bench_vllm._stream_single_request(
                client,
                endpoint="http://127.0.0.1:8000/v1/chat/completions",
                headers={},
                payload={"model": "m"},
            )

    res = asyncio.run(_run_stream_test())
    assert res["completion_tokens"] == pytest.approx(5.0)
    assert res["ttft_ms"] >= 0.0
    assert res["e2e_ms"] >= res["ttft_ms"]

    # Local train_sft outside --dry-run MUST fail fast without CUDA >= 12 GB (never mock!)
    img_path = tmp_path / "img.png"
    smart_resize_for_vlm(Image.new("RGB", (600, 400))).save(img_path)
    gt = _sample_verified_extraction(extra_items=1, ticker="VNM")
    tr_man = tmp_path / "train.json"
    te_man = tmp_path / "test.json"
    tr_man.write_text(
        json.dumps(
            {
                "manifest_sha256": "t1",
                "records": [
                    {
                        "record_id": "tr1",
                        "company_ticker": "VNM",
                        "doc_id": "VNM_2024",
                        "image_path": str(img_path),
                        "image_sha256": compute_file_sha256(img_path),
                        "gt_extraction": gt.model_dump(mode="json"),
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    te_man.write_text(json.dumps({"records": []}), encoding="utf-8")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train_sft",
            "--manifest",
            str(tr_man),
            "--test-manifest",
            str(te_man),
            "--val-manifest",
            str(te_man),
        ],
    )
    with pytest.raises(RuntimeError):
        train_sft.main()
    with pytest.raises(RuntimeError):
        resolve_training_gpu_config(device_probe=("RTX 3050", 4.0, 8, 6))


def test_lazy_vision_dataset_clamp_tokens_and_sft_trainer_kwargs(tmp_path: Path) -> None:
    img_path = tmp_path / "sample.png"
    smart_resize_for_vlm(Image.new("RGB", (600, 400))).save(img_path)

    # Normal image (~300 visual tokens) keeps 6000; extreme max_model_len clamps safely
    assert eval_extraction._clamp_vllm_max_tokens(
        6000, img_width=1120, img_height=896, max_model_len=8192
    ) == 6000
    assert eval_extraction._clamp_vllm_max_tokens(
        6000, img_width=1120, img_height=896, max_model_len=3000
    ) < 3000

    ds = train_sft.LazyVisionSftDataset(
        [{"resolved_image_path": str(img_path), "prompt": "hi", "target_json": "{}"}]
    )
    assert len(ds) == 1
    item = ds[0]
    # Enforce `[image, text]` M-RoPE position parity with DPO and vLLM serving
    assert item["messages"][0]["content"][0]["type"] == "image"
    assert item["messages"][0]["content"][1]["type"] == "text"
    assert item["messages"][1]["content"][0]["text"] == "{}"

    class _CfgNew:
        def __init__(self, *, output_dir: str, max_length: int, report_to: str) -> None:
            self.output_dir = output_dir
            self.max_length = max_length
            self.report_to = report_to

    class _TrainerNew:
        def __init__(
            self, *, model: Any, args: Any, data_collator: Any, train_dataset: Any,
            processing_class: Any,
        ) -> None:
            pass

    cfg_obj, tr_kwargs = train_sft.build_sft_trainer_kwargs(
        _TrainerNew,
        _CfgNew,
        model="m",
        tokenizer="tok",
        collator="col",
        train_dataset=ds,
        base_config_kwargs={"output_dir": "out", "max_seq_length": 6144, "report_to": "none"},
    )
    assert cfg_obj.max_length == 6144
    assert "processing_class" in tr_kwargs and "tokenizer" not in tr_kwargs

    class _CfgOld:
        def __init__(self, *, output_dir: str, max_seq_length: int, report_to: str) -> None:
            self.output_dir = output_dir
            self.max_seq_length = max_seq_length
            self.report_to = report_to

    class _TrainerOld:
        def __init__(
            self, *, model: Any, args: Any, data_collator: Any, train_dataset: Any, tokenizer: Any
        ) -> None:
            pass

    cfg_old, tr_old = train_sft.build_sft_trainer_kwargs(
        _TrainerOld,
        _CfgOld,
        model="m",
        tokenizer="tok",
        collator="col",
        train_dataset=ds,
        base_config_kwargs={"output_dir": "out", "max_seq_length": 6144, "report_to": "none"},
    )
    assert cfg_old.max_seq_length == 6144
    assert "tokenizer" in tr_old and "processing_class" not in tr_old


def test_stratified_smoke_sampling_prevents_invoice_starvation(tmp_path: Path) -> None:
    img_path = tmp_path / "img.png"
    smart_resize_for_vlm(Image.new("RGB", (600, 400))).save(img_path)
    img_sha = compute_file_sha256(img_path)

    inv_gt = FinancialExtraction(
        statement_type=StatementType.INVOICE,
        currency_unit=CurrencyUnit.UNKNOWN,
        is_partial_table=True,
        line_items=[],
        reported_totals=ReportedTotals(invoice_total=50.0),
    )
    bs_gt = _sample_verified_extraction(extra_items=1, ticker="VNM")

    # 25 alphabetically-first invoices followed by 5 Vietnamese balance sheets
    records: list[dict[str, Any]] = [
        {
            "record_id": f"cord_v2_{i:04d}",
            "doc_id": f"CORD_{i:04d}",
            "image_path": str(img_path),
            "image_sha256": img_sha,
            "gt_extraction": inv_gt.model_dump(mode="json"),
        }
        for i in range(25)
    ] + [
        {
            "record_id": f"vietfintab_{i:04d}",
            "company_ticker": "VNM",
            "doc_id": f"VNM_2024_{i}",
            "image_path": str(img_path),
            "image_sha256": img_sha,
            "gt_extraction": bs_gt.model_dump(mode="json"),
        }
        for i in range(5)
    ]

    manifest = tmp_path / "train.json"
    manifest.write_text(json.dumps({"records": records}), encoding="utf-8")
    kept, stats = build_sft_records(manifest, token_counter=_DummyTokenCounter(), limit=10)
    assert len(kept) == 10
    assert stats["labeled_eligible"] == 30
    st_types = {r["statement_type"] for r in kept}
    assert "balance_sheet" in st_types and "invoice" in st_types


def test_bench_vllm_skips_missing_unlabeled_pdf_images_and_eval_cache_preserves_gpu_cost(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    img_path = tmp_path / "labeled.png"
    smart_resize_for_vlm(Image.new("RGB", (600, 400))).save(img_path)
    img_sha = compute_file_sha256(img_path)
    gt = _sample_verified_extraction(extra_items=1, ticker="FPT")

    manifest = tmp_path / "test_manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "manifest_sha256": "e103ec7e4d4460ee",
                "records": [
                    {
                        "record_id": "pdf_missing_01",
                        "source": "tinixai/ocr_annual_financials/pdf_files",
                        "image_path": str(tmp_path / "does_not_exist.png"),
                        "gt_extraction": None,
                    },
                    {
                        "record_id": "vft_present_01",
                        "source": "WuanHP/VietFinTab",
                        "image_path": str(img_path),
                        "image_sha256": img_sha,
                        "gt_extraction": gt.model_dump(mode="json"),
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    payloads, sha = bench_vllm._prepare_encoded_payloads(
        manifest, max_images=4, max_tokens=1536, model="m"
    )
    assert sha == "e103ec7e4d4460ee"
    assert len(payloads) == 1

    # Verify vLLM evaluation preserves non-zero GPU cost across 100% SQLite cache hit
    def _mock_vllm(**_kwargs: Any) -> tuple[str, int, int, float]:
        time.sleep(0.05)
        return gt.model_dump_json(), 120, 60, 1800.0

    monkeypatch.setattr(eval_extraction, "_call_vllm_single", _mock_vllm)
    cache = IdempotentAPICache(tmp_path / "vllm_cost_cache.sqlite")
    labeled_only = [
        {
            "record_id": "vft_present_01",
            "image_path": str(img_path),
            "image_sha256": img_sha,
            "gt_extraction": gt.model_dump(mode="json"),
        }
    ]
    agg_fresh, meta_fresh = eval_extraction._evaluate_style(
        records=labeled_only,
        provider="vllm",
        model="m",
        constrained=True,
        cache=cache,
        budget_guard=APIBudgetGuard(max_budget_usd=1.0),
        dry_run=False,
        gpu_type="NVIDIA-L4-22GB",
        concurrency=2,
    )
    assert agg_fresh is not None
    assert meta_fresh["new_network_calls"] == 1
    assert agg_fresh.cost_per_1k_pages_usd > 0.0

    agg_cached, meta_cached = eval_extraction._evaluate_style(
        records=labeled_only,
        provider="vllm",
        model="m",
        constrained=True,
        cache=cache,
        budget_guard=APIBudgetGuard(max_budget_usd=1.0),
        dry_run=False,
        gpu_type="NVIDIA-L4-22GB",
        concurrency=2,
    )
    assert agg_cached is not None
    assert meta_cached["cache_hits"] == 1 and meta_cached["new_network_calls"] == 0
    assert agg_cached.cost_per_1k_pages_usd > 0.0


def test_dpo_dual_adapter_config_base_model_preservation_and_provenance_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Verify DPO preference sample matches PyArrow struct schema (`text: None` on image item)
    sample = train_dpo.build_dpo_preference_sample(
        {"prompt": "extract", "chosen_json": "{}", "rejected_json": '{"bad":1}'}, "img.png"
    )
    assert sample["prompt"][0]["content"][0] == {"type": "image", "text": None}
    assert sample["prompt"][0]["content"][1] == {"type": "text", "text": "extract"}

    # 2. Verify DPOConfig builder filters unknown args & sets dual-adapter names
    class _DummyDpoCfg:
        def __init__(
            self,
            *,
            output_dir: str,
            max_length: int,
            gradient_checkpointing: bool = False,
            model_adapter_name: str | None = None,
            ref_adapter_name: str | None = None,
        ) -> None:
            self.output_dir = output_dir
            self.max_length = max_length
            self.gradient_checkpointing = gradient_checkpointing
            self.model_adapter_name = model_adapter_name
            self.ref_adapter_name = ref_adapter_name

    dpo_kw = train_dpo.build_dpo_config_kwargs(
        _DummyDpoCfg,
        {"output_dir": "out", "max_length": 4096, "unsupported_future_flag": 123},
        enable_liger=False,
        model_adapter_name="policy",
        ref_adapter_name="sft_ref",
    )
    assert dpo_kw["gradient_checkpointing"] is True
    assert dpo_kw["model_adapter_name"] == "policy"
    assert dpo_kw["ref_adapter_name"] == "sft_ref"
    assert "unsupported_future_flag" not in dpo_kw

    # 3. Verify frozen model fails fast in `assert_has_trainable_parameters`
    class _Param:
        def __init__(self, grad: bool) -> None:
            self.requires_grad = grad

        def numel(self) -> int:
            return 16

    class _FrozenModel:
        def parameters(self) -> list[_Param]:
            return [_Param(False)]

    with pytest.raises(RuntimeError, match="0 trainable parameters"):
        train_sft.assert_has_trainable_parameters(_FrozenModel())

    # 4. Verify `resolve_effective_base_model` preserves local merged SFT base dir!
    sft_merged = tmp_path / "sft_7b_merged"
    sft_merged.mkdir()
    dpo_adapter = tmp_path / "dpo_7b_adapter"
    dpo_adapter.mkdir()
    (dpo_adapter / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": str(sft_merged)}), encoding="utf-8"
    )
    assert (
        merge_and_quantize.resolve_effective_base_model(
            requested_base_model=None, adapter_dir=dpo_adapter, model_size="7b"
        )
        == str(sft_merged)
    )

    # 5. Verify pixel bounds stamping (both v4 mutable & v5 read-only @property) and v4 sanitizer
    class _FakeImgProc:
        min_pixels = 3136
        max_pixels = 12845056
        size = {"shortest_edge": 3136, "longest_edge": 12845056}

    class _FakeProc:
        image_processor = _FakeImgProc()

    fp = _FakeProc()
    lock_processor_pixel_bounds(fp)
    assert fp.image_processor.min_pixels == VLM_MIN_PIXELS
    assert fp.image_processor.max_pixels == VLM_MAX_PIXELS
    assert fp.image_processor.size["longest_edge"] == VLM_MAX_PIXELS

    class _FakeV5ReadOnlyImgProc:
        def __init__(self) -> None:
            self.size = {"shortest_edge": 3136, "longest_edge": 12845056}

        @property
        def min_pixels(self) -> int:
            return int(self.size["shortest_edge"])

        @property
        def max_pixels(self) -> int:
            return int(self.size["longest_edge"])

    class _FakeV5Proc:
        def __init__(self) -> None:
            self.image_processor = _FakeV5ReadOnlyImgProc()

    fp_v5 = _FakeV5Proc()
    lock_processor_pixel_bounds(fp_v5)
    assert fp_v5.image_processor.min_pixels == VLM_MIN_PIXELS
    assert fp_v5.image_processor.max_pixels == VLM_MAX_PIXELS

    (sft_merged / "preprocessor_config.json").write_text(
        json.dumps({"min_pixels": 3136, "max_pixels": 12845056}), encoding="utf-8"
    )
    (sft_merged / "processor_config.json").write_text('{"v5": true}', encoding="utf-8")
    (sft_merged / "tokenizer_config.json").write_text(
        json.dumps({"extra_special_tokens": ["<|im_start|>"]}), encoding="utf-8"
    )
    train_sft.sanitize_tokenizer_config_for_v4(sft_merged)
    assert not (sft_merged / "processor_config.json").exists()
    tok_san = json.loads((sft_merged / "tokenizer_config.json").read_text(encoding="utf-8"))
    assert tok_san["extra_special_tokens"] == {}

    train_sft.stamp_preprocessor_pixel_config(sft_merged)
    stamped = json.loads((sft_merged / "preprocessor_config.json").read_text(encoding="utf-8"))
    assert stamped["min_pixels"] == VLM_MIN_PIXELS
    assert stamped["max_pixels"] == VLM_MAX_PIXELS

    # 6. Verify `file://` MLflow URI sets `used_local=True` and `reports/` does not dirty provenance
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "file:///content/drive/MyDrive/findoc-vlm/mlruns")
    uri, used_local = resolve_mlflow_tracking_uri(tmp_path)
    assert uri.startswith("file://") and used_local is True
    assert _is_non_report_dirty_line("?? reports/full/phase3_table2_vllm_serving.json") is False
    assert _is_non_report_dirty_line(" M src/training/train_sft.py") is True


def test_colab_phase3_notebooks_parse_valid_python_and_lock_contracts() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    for nb_name in ("02_colab_train_sft_dpo.ipynb", "03_colab_vllm_serve_bench.ipynb"):
        nb_path = repo_root / "notebooks" / nb_name
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        full_src: list[str] = []
        for cell_idx, cell in enumerate(nb["cells"]):
            if cell.get("cell_type") != "code":
                continue
            cleaned_lines: list[str] = []
            for raw_line in cell.get("source", []):
                stripped = raw_line.lstrip()
                if stripped.startswith(("!", "%")):
                    indent = raw_line[: len(raw_line) - len(stripped)]
                    cleaned_lines.append(f"{indent}pass\n")
                else:
                    cleaned_lines.append(raw_line)
            code_text = "".join(cleaned_lines)
            full_src.append("".join(cell.get("source", [])))
            try:
                ast.parse(code_text)
            except SyntaxError as exc:
                raise AssertionError(
                    f"SyntaxError in {nb_name} cell #{cell_idx}: {exc}"
                ) from exc

        joined = "\n".join(full_src)
        assert "Path('/content/work').mkdir" in joined
        assert '"min_pixels":200704,"max_pixels":1003520' in joined
        assert "--max-num-seqs" in joined and "32" in joined
        assert "--gpu-memory-utilization" in joined and "0.90" in joined
        assert "'--dtype', 'half'" in joined
        assert "'MPLBACKEND': 'Agg'" in joined
        assert "ninja-build" in joined
        if nb_name.startswith("03_"):
            assert "7b-sft-dpo-awq" in joined
            assert "7b-sft-awq" in joined

    # Ensure broken `from llmcompressor.utils import load_context` never returns
    mq_src = (repo_root / "src" / "training" / "merge_and_quantize.py").read_text(encoding="utf-8")
    assert "load_context" not in mq_src
    sft_src = (repo_root / "src" / "training" / "train_sft.py").read_text(encoding="utf-8")
    assert "max_seq_length=args.max_seq_length" in sft_src


def test_t4_fp16_amp_guard_casts_trainable_bf16_to_fp32_and_frozen_bf16_to_fp16() -> None:
    class _FakeDtypeMod:
        float32 = "fp32"
        float16 = "fp16"
        bfloat16 = "bf16"

    class _FakeTensor:
        def __init__(self, dtype: str, requires_grad: bool = False) -> None:
            self.dtype = dtype
            self.requires_grad = requires_grad
            self.data = self

        def to(self, target_dtype: str) -> _FakeTensor:
            self.dtype = target_dtype
            return self

    class _FakeModel:
        def __init__(self) -> None:
            self._params = [
                _FakeTensor("bf16", requires_grad=True),
                _FakeTensor("fp16", requires_grad=True),
                _FakeTensor("bf16", requires_grad=False),
                _FakeTensor("uint8", requires_grad=False),
            ]
            self._bufs = [_FakeTensor("bf16", requires_grad=False)]

        def parameters(self) -> list[_FakeTensor]:
            return self._params

        def buffers(self) -> list[_FakeTensor]:
            return self._bufs

    m = _FakeModel()
    stats = train_sft.ensure_amp_compatible_param_dtypes(m, fp16=True, dtype_module=_FakeDtypeMod)
    assert stats == {
        "trainable_cast_fp32": 2,
        "frozen_bf16_cast_fp16": 1,
        "buffers_bf16_cast_fp16": 1,
    }
    assert m._params[0].dtype == "fp32"
    assert m._params[1].dtype == "fp32"
    assert m._params[2].dtype == "fp16"
    assert m._params[3].dtype == "uint8"
    assert m._bufs[0].dtype == "fp16"

    # When fp16=False (L4 BF16 mode), tensors remain untouched
    m_l4 = _FakeModel()
    stats_l4 = train_sft.ensure_amp_compatible_param_dtypes(
        m_l4, fp16=False, dtype_module=_FakeDtypeMod
    )
    assert stats_l4["trainable_cast_fp32"] == 0
    assert m_l4._params[0].dtype == "bf16"
