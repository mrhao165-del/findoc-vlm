"""Deterministic zero-LLM accounting sanity verifier (3-state enum)."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field

from src.contracts.constants import ACCOUNTING_TOLERANCE_RATIO
from src.contracts.financial import FinancialExtraction, StatementType


class AccountingCheckStatus(StrEnum):
    VERIFIED = "verified"  # Required pairs exist AND pass within tolerance
    MISMATCH = "mismatch"  # Required pairs exist AND violate tolerance -> TRIGGERS ROUTER FALLBACK
    NOT_APPLICABLE = "not_applicable"  # Partial page / note lacking pair -> NO FALLBACK


class AccountingCheckResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: AccountingCheckStatus
    checks_evaluated: list[str] = Field(default_factory=list)
    max_relative_error: float | None = None
    details: str = ""


def _relative_error(lhs: float, rhs: float, denominator: float) -> float:
    return abs(lhs - rhs) / max(abs(denominator), 1.0)


def verify_accounting(
    extraction: FinancialExtraction,
    tolerance: float = ACCOUNTING_TOLERANCE_RATIO,
) -> AccountingCheckResult:
    """Evaluate deterministic accounting identities on `extraction.reported_totals`.

    Returns:
        - `VERIFIED`: At least one identity applies and ALL pass within `tolerance`.
        - `MISMATCH`: At least one identity violates `tolerance` (triggers Router fallback).
        - `NOT_APPLICABLE`: Partial table / continuation / note lacking required total pairs.
    """
    stmt = extraction.statement_type
    totals = extraction.reported_totals

    if stmt in (StatementType.FINANCIAL_NOTE, StatementType.OTHER):
        return AccountingCheckResult(
            status=AccountingCheckStatus.NOT_APPLICABLE,
            details=f"Statement type '{stmt.value}' has no deterministic total identity.",
        )

    checks_evaluated: list[str] = []
    errors: list[tuple[str, float]] = []

    if stmt == StatementType.BALANCE_SHEET:
        if totals.total_assets is not None and totals.total_liabilities_and_equity is not None:
            name = "total_assets == total_liabilities_and_equity"
            checks_evaluated.append(name)
            denom = max(abs(totals.total_assets), abs(totals.total_liabilities_and_equity))
            err = _relative_error(
                totals.total_assets, totals.total_liabilities_and_equity, denom
            )
            errors.append((name, err))

        if (
            totals.total_current_assets is not None
            and totals.total_non_current_assets is not None
            and totals.total_assets is not None
        ):
            name = "total_current_assets + total_non_current_assets == total_assets"
            checks_evaluated.append(name)
            lhs = totals.total_current_assets + totals.total_non_current_assets
            errors.append((name, _relative_error(lhs, totals.total_assets, totals.total_assets)))

        if (
            totals.total_liabilities is not None
            and totals.total_equity is not None
            and totals.total_liabilities_and_equity is not None
        ):
            name = "total_liabilities + total_equity == total_liabilities_and_equity"
            checks_evaluated.append(name)
            lhs = totals.total_liabilities + totals.total_equity
            rhs = totals.total_liabilities_and_equity
            errors.append((name, _relative_error(lhs, rhs, rhs)))

    elif stmt == StatementType.INCOME_STATEMENT:
        if (
            totals.net_revenue is not None
            and totals.cogs is not None
            and totals.gross_profit is not None
        ):
            name = "net_revenue - abs(cogs) == gross_profit"
            checks_evaluated.append(name)
            lhs = totals.net_revenue - abs(totals.cogs)
            errors.append((name, _relative_error(lhs, totals.gross_profit, totals.net_revenue)))

    elif stmt == StatementType.CASH_FLOW:
        if (
            totals.beginning_cash is not None
            and totals.net_cash_change is not None
            and totals.ending_cash is not None
        ):
            name = "beginning_cash + net_cash_change == ending_cash"
            checks_evaluated.append(name)
            lhs = totals.beginning_cash + totals.net_cash_change
            denom = max(abs(totals.ending_cash), abs(totals.beginning_cash))
            errors.append((name, _relative_error(lhs, totals.ending_cash, denom)))

    elif (
        stmt == StatementType.INVOICE
        and totals.invoice_subtotal is not None
        and totals.invoice_tax is not None
        and totals.invoice_total is not None
    ):
        name = "invoice_subtotal + invoice_tax == invoice_total"
        checks_evaluated.append(name)
        lhs = totals.invoice_subtotal + totals.invoice_tax
        err = _relative_error(lhs, totals.invoice_total, totals.invoice_total)
        errors.append((name, err))

    if not checks_evaluated:
        return AccountingCheckResult(
            status=AccountingCheckStatus.NOT_APPLICABLE,
            details="Required total pairs not present on page (partial table or continuation).",
        )

    max_err = max(err for _, err in errors)
    failing = [f"{name} (rel_err={err:.4%})" for name, err in errors if err > tolerance]

    if failing:
        return AccountingCheckResult(
            status=AccountingCheckStatus.MISMATCH,
            checks_evaluated=checks_evaluated,
            max_relative_error=max_err,
            details="Accounting mismatch: " + "; ".join(failing),
        )

    return AccountingCheckResult(
        status=AccountingCheckStatus.VERIFIED,
        checks_evaluated=checks_evaluated,
        max_relative_error=max_err,
        details=f"All {len(checks_evaluated)} accounting check(s) passed within {tolerance:.2%}.",
    )
