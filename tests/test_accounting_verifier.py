"""Unit tests for the deterministic 3-state accounting verifier."""

from __future__ import annotations

from src.contracts import (
    AccountingCheckStatus,
    CurrencyUnit,
    FinancialExtraction,
    ReportedTotals,
    StatementType,
    verify_accounting,
)


def _make_extraction(
    stmt: StatementType,
    totals: ReportedTotals,
    *,
    is_partial: bool = False,
) -> FinancialExtraction:
    return FinancialExtraction(
        company_ticker="VNM",
        fiscal_year=2024,
        primary_period_label="31/12/2024",
        statement_type=stmt,
        currency_unit=CurrencyUnit.MILLION_VND,
        is_partial_table=is_partial,
        reported_totals=totals,
    )


def test_balance_sheet_verified_within_tolerance() -> None:
    extraction = _make_extraction(
        StatementType.BALANCE_SHEET,
        ReportedTotals(
            total_current_assets=35_000_000.0,
            total_non_current_assets=20_000_000.0,
            total_assets=55_000_000.0,
            total_liabilities=20_000_000.0,
            total_equity=35_000_100.0,  # tiny rounding diff well under 0.5%
            total_liabilities_and_equity=55_000_000.0,
        ),
    )
    res = verify_accounting(extraction)
    assert res.status == AccountingCheckStatus.VERIFIED
    assert len(res.checks_evaluated) == 3
    assert res.max_relative_error is not None
    assert res.max_relative_error < 0.005


def test_balance_sheet_mismatch_triggers_fallback_state() -> None:
    extraction = _make_extraction(
        StatementType.BALANCE_SHEET,
        ReportedTotals(
            total_assets=55_000_000.0,
            total_liabilities_and_equity=49_000_000.0,  # ~10.9% mismatch (e.g. mixed year column)
        ),
    )
    res = verify_accounting(extraction)
    assert res.status == AccountingCheckStatus.MISMATCH
    assert res.max_relative_error is not None
    assert res.max_relative_error > 0.005


def test_balance_sheet_partial_page_returns_not_applicable() -> None:
    # Page 1 of a multi-page Balance Sheet showing ONLY Assets (no Liabilities & Equity)
    extraction = _make_extraction(
        StatementType.BALANCE_SHEET,
        ReportedTotals(total_assets=55_000_000.0),
        is_partial=True,
    )
    res = verify_accounting(extraction)
    assert res.status == AccountingCheckStatus.NOT_APPLICABLE
    assert res.checks_evaluated == []


def test_income_statement_handles_negative_and_positive_cogs() -> None:
    # VAS often reports COGS as positive OR negative in parentheses
    for cogs_val in (35_000.0, -35_000.0):
        res = verify_accounting(
            _make_extraction(
                StatementType.INCOME_STATEMENT,
                ReportedTotals(net_revenue=60_000.0, cogs=cogs_val, gross_profit=25_000.0),
            )
        )
        assert res.status == AccountingCheckStatus.VERIFIED

    bad = verify_accounting(
        _make_extraction(
            StatementType.INCOME_STATEMENT,
            ReportedTotals(net_revenue=60_000.0, cogs=35_000.0, gross_profit=30_000.0),
        )
    )
    assert bad.status == AccountingCheckStatus.MISMATCH

    partial = verify_accounting(
        _make_extraction(
            StatementType.INCOME_STATEMENT,
            ReportedTotals(net_revenue=60_000.0),
            is_partial=True,
        )
    )
    assert partial.status == AccountingCheckStatus.NOT_APPLICABLE


def test_cash_flow_and_invoice_checks() -> None:
    cf_ok = verify_accounting(
        _make_extraction(
            StatementType.CASH_FLOW,
            ReportedTotals(beginning_cash=1_000.0, net_cash_change=-250.0, ending_cash=750.0),
        )
    )
    assert cf_ok.status == AccountingCheckStatus.VERIFIED

    cf_bad = verify_accounting(
        _make_extraction(
            StatementType.CASH_FLOW,
            ReportedTotals(beginning_cash=1_000.0, net_cash_change=-250.0, ending_cash=900.0),
        )
    )
    assert cf_bad.status == AccountingCheckStatus.MISMATCH

    inv_ok = verify_accounting(
        _make_extraction(
            StatementType.INVOICE,
            ReportedTotals(
                invoice_subtotal=10_000_000.0,
                invoice_tax=800_000.0,
                invoice_total=10_800_000.0,
            ),
        )
    )
    assert inv_ok.status == AccountingCheckStatus.VERIFIED

    inv_bad = verify_accounting(
        _make_extraction(
            StatementType.INVOICE,
            ReportedTotals(
                invoice_subtotal=10_000_000.0,
                invoice_tax=800_000.0,
                invoice_total=12_000_000.0,
            ),
        )
    )
    assert inv_bad.status == AccountingCheckStatus.MISMATCH


def test_financial_note_and_other_always_not_applicable() -> None:
    for stmt in (StatementType.FINANCIAL_NOTE, StatementType.OTHER):
        res = verify_accounting(
            _make_extraction(
                stmt,
                ReportedTotals(total_assets=100.0, total_liabilities_and_equity=999.0),
            )
        )
        assert res.status == AccountingCheckStatus.NOT_APPLICABLE
