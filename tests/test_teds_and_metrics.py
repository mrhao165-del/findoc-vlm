"""Unit tests for TEDS, Field F1, Accounting Rate, VietFinTab XML parser, and Eval CLI."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pytest
from PIL import Image

from benchmarks import eval_extraction
from src.contracts.accounting_verifier import AccountingCheckStatus
from src.contracts.api_cache import APIBudgetGuard, BudgetExceededError, IdempotentAPICache
from src.contracts.financial import (
    CurrencyUnit,
    FinancialExtraction,
    FinancialLineItem,
    ReportedTotals,
    StatementType,
)
from src.data.image_utils import smart_resize_for_vlm
from src.data.vietfintab_parser import reconstruct_vietfintab_sample
from src.eval.metrics import aggregate_metrics, evaluate_sample
from src.eval.teds import compute_teds, extraction_to_html_table


def _sample_balance_sheet(
    *,
    total_le: float = 1000.0,
    unit: CurrencyUnit = CurrencyUnit.MILLION_VND,
) -> FinancialExtraction:
    return FinancialExtraction(
        company_ticker="VNM",
        fiscal_year=2024,
        primary_period_label="31/12/2024",
        statement_type=StatementType.BALANCE_SHEET,
        currency_unit=unit,
        line_items=[
            FinancialLineItem(
                code="100",
                label_vi="Tài sản ngắn hạn",
                period_label="31/12/2024",
                value=600.0,
                is_total_row=True,
            ),
            FinancialLineItem(
                code="270",
                label_vi="Tổng cộng tài sản",
                period_label="31/12/2024",
                value=1000.0,
                is_total_row=True,
            ),
            FinancialLineItem(
                code="440",
                label_vi="Tổng cộng nguồn vốn",
                period_label="31/12/2024",
                value=total_le,
                is_total_row=True,
            ),
        ],
        reported_totals=ReportedTotals(
            total_current_assets=600.0,
            total_assets=1000.0,
            total_liabilities_and_equity=total_le,
        ),
    )


def test_teds_struct_vs_full_and_edge_cases() -> None:
    gt = _sample_balance_sheet()
    gt_html = extraction_to_html_table(gt)

    res_same = compute_teds(gt_html, gt_html)
    assert res_same.teds_struct == pytest.approx(1.0)
    assert res_same.teds_full == pytest.approx(1.0)

    # Modify value only -> structure stays 1.0, full drops below 1.0
    pred_diff_val = _sample_balance_sheet(total_le=9999.0)
    res_val = compute_teds(extraction_to_html_table(pred_diff_val), gt_html)
    assert res_val.teds_struct == pytest.approx(1.0)
    assert 0.5 < res_val.teds_full < 1.0

    # Empty vs empty == 1.0; empty vs non-empty == 0.0
    assert compute_teds("", "").teds_full == pytest.approx(1.0)
    assert compute_teds("", gt_html).teds_struct == pytest.approx(0.0)
    assert compute_teds("", gt_html).teds_full == pytest.approx(0.0)


def test_metrics_field_f1_cross_unit_and_accounting_denominator() -> None:
    gt_verified = _sample_balance_sheet(total_le=1000.0, unit=CurrencyUnit.MILLION_VND)
    # Prediction uses BILLION_VND equivalents -> cross-unit canonicalization MUST match 100%
    pred_billion = FinancialExtraction(
        company_ticker="VNM",
        fiscal_year=2024,
        primary_period_label="31/12/2024",
        statement_type=StatementType.BALANCE_SHEET,
        currency_unit=CurrencyUnit.BILLION_VND,
        line_items=[
            FinancialLineItem(
                code="100",
                label_vi="Tài sản ngắn hạn",
                period_label="31/12/2024",
                value=0.6,
                is_total_row=True,
            ),
            FinancialLineItem(
                code="270",
                label_vi="Tổng cộng tài sản",
                period_label="31/12/2024",
                value=1.0,
                is_total_row=True,
            ),
            FinancialLineItem(
                code="440",
                label_vi="Tổng cộng nguồn vốn",
                period_label="31/12/2024",
                value=1.0,
                is_total_row=True,
            ),
        ],
        reported_totals=ReportedTotals(
            total_current_assets=0.6,
            total_assets=1.0,
            total_liabilities_and_equity=1.0,
        ),
    )

    s1 = evaluate_sample(
        record_id="r1",
        raw_output=pred_billion.model_dump_json(),
        gt_extraction=gt_verified,
    )
    assert s1.raw_json_valid is True
    assert s1.gt_accounting_status == AccountingCheckStatus.VERIFIED
    assert s1.pred_accounting_status == AccountingCheckStatus.VERIFIED
    # Only currency_unit enum itself differs (1 mismatch), all values match canonically
    assert s1.field_f1 > 0.85

    # Partial page (`not_applicable`) MUST NOT affect accounting_verified_rate denominator
    gt_partial = FinancialExtraction(
        company_ticker="VNM",
        fiscal_year=2024,
        statement_type=StatementType.FINANCIAL_NOTE,
        currency_unit=CurrencyUnit.MILLION_VND,
        is_partial_table=True,
    )
    s2 = evaluate_sample(
        record_id="r2",
        raw_output="```json\n" + gt_partial.model_dump_json() + "\n```",
        gt_extraction=gt_partial,
    )
    assert s2.raw_json_valid is False  # markdown fence fails strict raw JSON check
    assert s2.fenced_json_valid is True
    assert s2.gt_accounting_status == AccountingCheckStatus.NOT_APPLICABLE

    agg = aggregate_metrics([s1, s2], eval_mode="unconstrained")
    assert agg.unconstrained_json_validity_rate == pytest.approx(0.5)
    assert agg.diagnostic_fenced_json_validity_rate == pytest.approx(1.0)
    assert agg.accounting_applicable_count == 1
    assert agg.accounting_verified_count == 1
    assert agg.accounting_verified_rate == pytest.approx(1.0)


def test_vietfintab_geometric_xml_ocr_reconstruction() -> None:
    xml_text = """
    <annotation>
      <object>
        <name>table</name>
        <bndbox><xmin>0</xmin><ymin>0</ymin><xmax>600</xmax><ymax>200</ymax></bndbox>
      </object>
      <object>
        <name>table row</name>
        <bndbox><xmin>0</xmin><ymin>0</ymin><xmax>600</xmax><ymax>60</ymax></bndbox>
      </object>
      <object>
        <name>table row</name>
        <bndbox><xmin>0</xmin><ymin>60</ymin><xmax>600</xmax><ymax>130</ymax></bndbox>
      </object>
      <object>
        <name>table row</name>
        <bndbox><xmin>0</xmin><ymin>130</ymin><xmax>600</xmax><ymax>200</ymax></bndbox>
      </object>
      <object>
        <name>table column</name>
        <bndbox><xmin>0</xmin><ymin>0</ymin><xmax>300</xmax><ymax>200</ymax></bndbox>
      </object>
      <object>
        <name>table column</name>
        <bndbox><xmin>300</xmin><ymin>0</ymin><xmax>450</xmax><ymax>200</ymax></bndbox>
      </object>
      <object>
        <name>table column</name>
        <bndbox><xmin>450</xmin><ymin>0</ymin><xmax>600</xmax><ymax>200</ymax></bndbox>
      </object>
      <object>
        <name>table column header</name>
        <bndbox><xmin>0</xmin><ymin>0</ymin><xmax>600</xmax><ymax>60</ymax></bndbox>
      </object>
      <object>
        <name>table spanning cell</name>
        <bndbox><xmin>900</xmin><ymin>900</ymin><xmax>950</xmax><ymax>950</ymax></bndbox>
      </object>
    </annotation>
    """
    ocr_json = {
        "ocr": [
            {"text": "Chỉ tiêu", "bbox": [20, 15, 120, 45]},
            {"text": "31/12/2023", "bbox": [320, 15, 430, 45]},
            {"text": "31/12/2022", "bbox": [470, 15, 580, 45]},
            {"text": "Tổng tài sản cố định", "bbox": [10, 75, 220, 110]},
            {"text": "500.000", "bbox": [330, 75, 440, 110]},
            {"text": "400.000", "bbox": [480, 75, 590, 110]},
            {"text": "Tổng cộng nguồn vốn", "bbox": [10, 145, 230, 180]},
            {"text": "1.500.000", "bbox": [330, 145, 440, 180]},
            {"text": "1.200.000", "bbox": [480, 145, 590, 180]},
        ]
    }
    meta = {"id": "MB_CN_2023_0", "company": "MB", "quarter": "CN", "year": 2023}

    table_html, ext, complexity = reconstruct_vietfintab_sample(xml_text, ocr_json, meta)
    assert "<thead>" in table_html
    assert ext.company_ticker == "MBB"  # canonicalized alias
    assert ext.statement_type == StatementType.BALANCE_SHEET
    assert ext.primary_period_label == "31/12/2023"
    # Guard: "Tổng tài sản cố định" MUST NOT collide with total_assets ("Tổng cộng tài sản")
    assert ext.reported_totals.total_assets is None
    assert ext.reported_totals.total_liabilities_and_equity == pytest.approx(1_500_000.0)
    assert complexity == "nested_or_scanned"

    # Canonical evaluation MUST give TEDS=1.0 when pred==gt even if raw gt_html has extra cols
    perfect_score = evaluate_sample(
        record_id="perfect_vietfintab",
        raw_output=ext.model_dump_json(),
        gt_extraction=ext,
        gt_html="<table><thead><tr><th>Extra Col</th></tr></thead><tbody></tbody></table>",
    )
    assert perfect_score.teds_full == pytest.approx(1.0)
    assert perfect_score.field_f1 == pytest.approx(1.0)
    assert "primary_period_label" in eval_extraction.EXTRACTION_PROMPT
    assert "reported_totals" in eval_extraction.EXTRACTION_PROMPT

    # Regression guard: period label with header unit ("Tại ngày 1.1.2023 VND") matches "1.1.2023"
    from src.eval.metrics import _normalize_period

    assert _normalize_period("Tại ngày 1.1.2023 VND") == _normalize_period("1.1.2023")


def test_teds_60_row_myers_performance_regression() -> None:
    items = [
        FinancialLineItem(
            code=str(100 + i),
            label_vi=f"Chỉ tiêu tài chính dòng số {i}",
            period_label=p,
            value=float(i * 1000),
        )
        for i in range(60)
        for p in ("2024", "2023")
    ]
    ext1 = FinancialExtraction(
        statement_type=StatementType.BALANCE_SHEET,
        currency_unit=CurrencyUnit.MILLION_VND,
        line_items=items,
    )
    items2 = list(items)
    items2[5] = FinancialLineItem(
        code="102", label_vi="Chỉ tiêu sửa", period_label="2023", value=99999.0
    )
    ext2 = FinancialExtraction(
        statement_type=StatementType.BALANCE_SHEET,
        currency_unit=CurrencyUnit.MILLION_VND,
        line_items=items2,
    )
    h1 = extraction_to_html_table(ext1)
    h2 = extraction_to_html_table(ext2)
    t0 = time.perf_counter()
    res = compute_teds(h1, h2)
    elapsed_s = time.perf_counter() - t0
    assert res.teds_struct == pytest.approx(0.984026, abs=1e-4)
    assert res.teds_full == pytest.approx(0.980831, abs=1e-4)
    # Must stay well below 3.5s (previously 10.7s before Myers bit-parallel + cache optimization)
    assert elapsed_s < 3.5


def test_eval_extraction_dry_run_zero_network_and_cache_isolation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Build tiny valid resized image + manifest
    img_path = tmp_path / "sample.png"
    smart_resize_for_vlm(Image.new("RGB", (600, 400), color=(255, 255, 255))).save(img_path)
    gt = _sample_balance_sheet()
    manifest_path = tmp_path / "test_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "manifest_sha256": "deadbeef1234",
                "records": [
                    {
                        "record_id": "rec_01",
                        "image_path": str(img_path),
                        "gt_extraction": gt.model_dump(mode="json"),
                        "gt_html": extraction_to_html_table(gt),
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    # Monkeypatch network calls to raise immediately if --dry-run touches network
    def _forbid_network(*args: object, **kwargs: object) -> object:
        raise AssertionError("Dry-run MUST NOT invoke any network client!")

    monkeypatch.setattr(eval_extraction, "_call_gemini_single", _forbid_network)
    monkeypatch.setattr(eval_extraction, "_call_vllm_single", _forbid_network)

    cache_db = tmp_path / "cache.sqlite"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "eval_extraction",
            "--provider",
            "gemini",
            "--mode",
            "smoke",
            "--manifest",
            str(manifest_path),
            "--cache-db",
            str(cache_db),
            "--dry-run",
        ],
    )
    eval_extraction.main()
    out = json.loads(capsys.readouterr().out)
    assert out["dry_run"] is True
    assert out["sample_size"] == 1
    assert len(out["styles"]) == 2  # unconstrained + constrained

    # Verify budget halt BEFORE uncached call
    cache = IdempotentAPICache(cache_db)
    guard = APIBudgetGuard(max_budget_usd=0.00001)
    recs = json.loads(manifest_path.read_text(encoding="utf-8"))["records"]
    with pytest.raises(BudgetExceededError):
        eval_extraction._evaluate_style(
            records=recs,
            provider="gemini",
            model="gemini-2.5-flash",
            constrained=True,
            cache=cache,
            budget_guard=guard,
            dry_run=False,
            gpu_type="CPU",
        )

    # Verify Run 1 -> Run 2 cache hit: marginal_spend_usd==0.0 AND cost_per_1k_pages_usd preserved
    monkeypatch.setenv("GEMINI_API_KEY", "unit-test-only-stub-key")

    class _FakeUsage:
        prompt_token_count = 1500
        candidates_token_count = 400
        thoughts_token_count = 0

    class _FakeResp:
        text = gt.model_dump_json()
        usage_metadata = _FakeUsage()

    call_counter = {"n": 0}

    def _fake_gemini_network(**kwargs: object) -> tuple[str, int, int, float]:
        call_counter["n"] += 1
        return _FakeResp.text, 1500, 400, 120.0

    monkeypatch.setattr(eval_extraction, "_call_gemini_single", _fake_gemini_network)

    agg1, meta1 = eval_extraction._evaluate_style(
        records=recs,
        provider="gemini",
        model="gemini-2.5-flash",
        constrained=True,
        cache=cache,
        budget_guard=APIBudgetGuard(max_budget_usd=1.0),
        dry_run=False,
        gpu_type="CPU",
    )
    assert agg1 is not None
    assert call_counter["n"] == 1
    assert meta1["new_network_calls"] == 1
    assert meta1["marginal_spend_usd"] > 0.0
    assert agg1.cost_per_1k_pages_usd > 0.0

    # Run 2 MUST hit cache (0 new calls, marginal_spend_usd==0.0, SAME cost_per_1k_pages_usd!)
    agg2, meta2 = eval_extraction._evaluate_style(
        records=recs,
        provider="gemini",
        model="gemini-2.5-flash",
        constrained=True,
        cache=cache,
        budget_guard=APIBudgetGuard(max_budget_usd=1.0),
        dry_run=False,
        gpu_type="CPU",
    )
    assert agg2 is not None
    assert call_counter["n"] == 1  # No extra network call made
    assert meta2["cache_hits"] == 1
    assert meta2["new_network_calls"] == 0
    assert meta2["marginal_spend_usd"] == 0.0
    assert agg2.cost_per_1k_pages_usd == pytest.approx(agg1.cost_per_1k_pages_usd)


def test_gemini_config_uses_strict_json_schema_and_fails_fast_on_404(
    tmp_path: Path,
) -> None:
    cfg = eval_extraction._build_gemini_config(model="gemini-3.5-flash-lite", constrained=True)
    assert cfg.response_mime_type == "application/json"
    assert isinstance(cfg.response_json_schema, dict)
    assert cfg.response_schema is None
    assert cfg.thinking_config is None

    # Permanent 404 NOT_FOUND must fail fast on attempt 1 without sleeping/retrying
    attempts = {"n": 0}

    class _Fail404Models:
        def generate_content(self, **kwargs: object) -> object:
            attempts["n"] += 1
            raise RuntimeError("404 NOT_FOUND: deprecated model")

    class _FakeClient:
        models = _Fail404Models()

    img = tmp_path / "tiny.png"
    smart_resize_for_vlm(Image.new("RGB", (600, 400))).save(img)
    with pytest.raises(RuntimeError, match="Permanent Gemini API error"):
        eval_extraction._call_gemini_single(
            client=_FakeClient(),
            model="gemini-2.5-flash",
            image_path=img,
            constrained=True,
        )
    assert attempts["n"] == 1


def test_metrics_prioritizes_label_vi_over_english_label_norm_and_invoice_period() -> None:
    gt = FinancialExtraction(
        company_ticker="VJC",
        fiscal_year=2023,
        primary_period_label="31/12/2023",
        statement_type=StatementType.FINANCIAL_NOTE,
        currency_unit=CurrencyUnit.VND,
        line_items=[
            FinancialLineItem(
                label_vi="Vay ngân hàng (iii)",
                label_norm="vay ngân hàng (iii)",
                period_label="31/12/2023",
                value=309_745_847_108.0,
            )
        ],
    )
    pred = FinancialExtraction(
        company_ticker="VJC",
        fiscal_year=2023,
        primary_period_label="31/12/2023",
        statement_type=StatementType.FINANCIAL_NOTE,
        currency_unit=CurrencyUnit.VND,
        line_items=[
            FinancialLineItem(
                label_vi="Vay ngân hàng (iii)",
                label_norm="bank_loans",
                period_label="31/12/2023",
                value=309_745_847_108.0,
            )
        ],
    )
    res_note = evaluate_sample(
        record_id="label_vi_priority",
        raw_output=pred.model_dump_json(),
        gt_extraction=gt,
    )
    assert res_note.field_f1 == pytest.approx(1.0)

    gt_inv = FinancialExtraction(
        primary_period_label="receipt",
        statement_type=StatementType.INVOICE,
        currency_unit=CurrencyUnit.UNKNOWN,
        line_items=[
            FinancialLineItem(
                label_vi="Nasi Campur Bali",
                label_norm="nasi campur bali",
                period_label="receipt",
                value=75_000.0,
            )
        ],
    )
    pred_inv = FinancialExtraction(
        statement_type=StatementType.INVOICE,
        currency_unit=CurrencyUnit.UNKNOWN,
        line_items=[
            FinancialLineItem(
                label_vi="Nasi Campur Bali",
                label_norm=None,
                period_label="",
                value=75_000.0,
            )
        ],
    )
    res_inv = evaluate_sample(
        record_id="invoice_period",
        raw_output=pred_inv.model_dump_json(),
        gt_extraction=gt_inv,
    )
    assert res_inv.field_f1 == pytest.approx(1.0)


def test_vietfintab_parser_detects_roman_col0_and_bank_vas_totals() -> None:
    from src.contracts.accounting_verifier import verify_accounting

    def _obj(name: str, x0: int, y0: int, x1: int, y1: int) -> str:
        return (
            f"<object><name>{name}</name><bndbox>"
            f"<xmin>{x0}</xmin><ymin>{y0}</ymin><xmax>{x1}</xmax><ymax>{y1}</ymax>"
            "</bndbox></object>"
        )

    xml_text = "\n".join(
        [
            "<annotation>",
            _obj("table", 0, 0, 700, 300),
            _obj("table row", 0, 0, 700, 60),
            _obj("table row", 0, 60, 700, 120),
            _obj("table row", 0, 120, 700, 180),
            _obj("table row", 0, 180, 700, 240),
            _obj("table row", 0, 240, 700, 300),
            _obj("table column", 0, 0, 70, 300),
            _obj("table column", 70, 0, 400, 300),
            _obj("table column", 400, 0, 550, 300),
            _obj("table column", 550, 0, 700, 300),
            _obj("table column header", 0, 0, 700, 60),
            "</annotation>",
        ]
    )
    ocr_json = {
        "ocr": [
            {"text": "TT", "bbox": [10, 15, 50, 45]},
            {"text": "Chỉ tiêu", "bbox": [100, 15, 220, 45]},
            {"text": "Số đầu năm", "bbox": [410, 15, 540, 45]},
            {"text": "Số cuối năm (triệu đồng)", "bbox": [560, 15, 690, 45]},
            {"text": "I.", "bbox": [10, 75, 40, 105]},
            {"text": "TỔNG TÀI SẢN CÓ 4", "bbox": [80, 75, 360, 105]},
            {"text": "1.600.000", "bbox": [420, 75, 540, 105]},
            {"text": "1.808.429.764", "bbox": [560, 75, 690, 105]},
            {"text": "II.", "bbox": [10, 135, 40, 165]},
            {"text": "TỔNG NỢ PHẢI TRẢI", "bbox": [80, 135, 360, 165]},
            {"text": "1.500.000", "bbox": [420, 135, 540, 165]},
            {"text": "1.700.262.107", "bbox": [560, 135, 690, 165]},
            {"text": "III.", "bbox": [10, 195, 45, 225]},
            {"text": "TỔNG VỐN CHỦ SỞ HỮU", "bbox": [80, 195, 360, 225]},
            {"text": "100.000", "bbox": [420, 195, 540, 225]},
            {"text": "108.167.657", "bbox": [560, 195, 690, 225]},
            {"text": "IV.", "bbox": [10, 255, 45, 285]},
            {"text": "TỔNG NỢ PHẢI TRẢ VÀ VÓN CHỦ SỞ HỮU", "bbox": [80, 255, 390, 285]},
            {"text": "1.600.000", "bbox": [420, 255, 540, 285]},
            {"text": "1.808.429.764", "bbox": [560, 255, 690, 285]},
        ]
    }
    meta = {"id": "VTB_CN_2023_78", "company": "VTB", "quarter": "CN", "year": 2023}
    _, ext, _ = reconstruct_vietfintab_sample(xml_text, ocr_json, meta)
    assert ext.company_ticker == "CTG"
    assert ext.statement_type == StatementType.BALANCE_SHEET
    assert "Số cuối năm" in (ext.primary_period_label or "")
    assert ext.reported_totals.total_assets == pytest.approx(1_808_429_764.0)
    assert ext.reported_totals.total_liabilities == pytest.approx(1_700_262_107.0)
    assert ext.reported_totals.total_equity == pytest.approx(108_167_657.0)
    assert ext.reported_totals.total_liabilities_and_equity == pytest.approx(1_808_429_764.0)
    assert verify_accounting(ext).status == AccountingCheckStatus.VERIFIED
