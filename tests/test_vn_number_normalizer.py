"""Unit tests for Vietnamese financial number & Unicode text normalizers (30+ edge cases)."""

from __future__ import annotations

import unicodedata

import pytest

from src.contracts.financial import CurrencyUnit
from src.eval.vn_number_normalizer import (
    canonicalize_to_vnd,
    infer_document_decimal_hint,
    normalize_vi_text,
    normalize_vn_number,
)


@pytest.mark.parametrize(
    ("raw", "unit", "hint", "expected"),
    [
        # Null / dash / blank markers vs explicit zeroes
        (None, CurrencyUnit.VND, None, None),
        ("", CurrencyUnit.VND, None, None),
        ("   ", CurrencyUnit.VND, None, None),
        ("-", CurrencyUnit.VND, None, None),
        ("–", CurrencyUnit.VND, None, None),
        ("—", CurrencyUnit.VND, None, None),
        ("--", CurrencyUnit.VND, None, None),
        ("N/A", CurrencyUnit.VND, None, None),
        ("0", CurrencyUnit.VND, None, 0.0),
        ("0,00", CurrencyUnit.VND, None, 0.0),
        ("0.0", CurrencyUnit.VND, None, 0.0),
        ("(0)", CurrencyUnit.VND, None, 0.0),
        # Booleans & NaN/Inf guarded safely
        (True, CurrencyUnit.VND, None, None),
        (float("nan"), CurrencyUnit.VND, None, None),
        (float("inf"), CurrencyUnit.VND, None, None),
        # Standard Vietnamese formatting (. thousands, , decimal)
        ("1.234.567", CurrencyUnit.VND, None, 1_234_567.0),
        ("1.234.567,89", CurrencyUnit.VND, None, 1_234_567.89),
        ("500.000", CurrencyUnit.VND, None, 500_000.0),
        ("12,5", CurrencyUnit.MILLION_VND, None, 12.5),
        ("12,50", CurrencyUnit.MILLION_VND, None, 12.5),
        # Standard English formatting (, thousands, . decimal)
        ("1,234,567", CurrencyUnit.USD, None, 1_234_567.0),
        ("1,234,567.89", CurrencyUnit.USD, None, 1_234_567.89),
        ("500,000", CurrencyUnit.VND, None, 500_000.0),
        ("12.5", CurrencyUnit.BILLION_VND, None, 12.5),
        # Parentheses negatives & leading/trailing signs
        ("(1.234.567)", CurrencyUnit.VND, None, -1_234_567.0),
        ("(1,234.50)", CurrencyUnit.USD, None, -1_234.5),
        ("- 2.500.000", CurrencyUnit.VND, None, -2_500_000.0),
        ("2.500.000-", CurrencyUnit.VND, None, -2_500_000.0),
        # NBSP and space thousand separators + currency suffixes
        ("1\u00a0234\u00a0567", CurrencyUnit.VND, None, 1_234_567.0),
        ("60.000 VND", CurrencyUnit.VND, None, 60_000.0),
        ("(15.000) VNĐ", CurrencyUnit.THOUSAND_VND, None, -15_000.0),
        ("(15.000 VNĐ)", CurrencyUnit.THOUSAND_VND, None, -15_000.0),
        ("-(15.000)", CurrencyUnit.VND, None, -15_000.0),
        ("()", CurrencyUnit.VND, None, None),
        # Billion VND single-dot/comma 3-digit disambiguation
        ("12.345", CurrencyUnit.BILLION_VND, None, 12.345),
        ("60.000", CurrencyUnit.BILLION_VND, None, 60_000.0),
        ("12.345", CurrencyUnit.BILLION_VND, "vn", 12_345.0),
        ("0.125", CurrencyUnit.VND, None, 0.125),
        ("0,125", CurrencyUnit.VND, None, 0.125),
    ],
)
def test_normalize_vn_number_edge_cases(
    raw: str | float | int | None,
    unit: CurrencyUnit,
    hint: str | None,
    expected: float | None,
) -> None:
    res = normalize_vn_number(raw, unit, decimal_hint=hint)  # type: ignore[arg-type]
    if expected is None:
        assert res is None
    else:
        assert res == pytest.approx(expected)


def test_infer_document_decimal_hint_and_canonicalize() -> None:
    assert infer_document_decimal_hint(["1.234.567,89", "12,50", "500.000"]) == "vn"
    assert infer_document_decimal_hint(["21.814.105", "555.946"]) == "vn"
    assert (
        normalize_vn_number(
            "555.946",
            CurrencyUnit.MILLION_VND,
            decimal_hint=infer_document_decimal_hint(["21.814.105", "555.946"]),
        )
        == pytest.approx(555_946.0)
    )
    assert infer_document_decimal_hint(["1,234,567.89", "12.50", "500,000"]) == "en"
    assert infer_document_decimal_hint(["1,234,567", "555,946"]) == "en"
    assert infer_document_decimal_hint(["1000", "2000"]) is None

    assert canonicalize_to_vnd(12.5, CurrencyUnit.MILLION_VND) == pytest.approx(12_500_000.0)
    assert canonicalize_to_vnd(5.0, CurrencyUnit.THOUSAND_VND) == pytest.approx(5_000.0)
    assert canonicalize_to_vnd(2.0, CurrencyUnit.BILLION_VND) == pytest.approx(2_000_000_000.0)
    assert canonicalize_to_vnd(100.0, CurrencyUnit.USD) == pytest.approx(100.0)
    assert canonicalize_to_vnd(None, CurrencyUnit.VND) is None


def test_normalize_vi_text_handles_nfc_vs_nfd() -> None:
    nfc = unicodedata.normalize("NFC", "Lợi\u00a0nhuận\tthuần – 2024")
    nfd = unicodedata.normalize("NFD", "Lợi nhuận thuần — 2024")
    assert normalize_vi_text(nfc) == normalize_vi_text(nfd) == "lợi nhuận thuần - 2024"
