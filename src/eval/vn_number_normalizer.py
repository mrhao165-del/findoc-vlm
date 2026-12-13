"""Vietnamese financial number and Unicode text normalizers for Eval & Accounting checks."""

from __future__ import annotations

import math
import re
import unicodedata
from collections.abc import Iterable
from typing import Literal

from src.contracts.financial import CurrencyUnit

DecimalHint = Literal["vn", "en"]

_NULL_MARKERS: frozenset[str] = frozenset(
    {"", "-", "--", "---", "–", "—", "n/a", "na", "null", "none", "nil"}
)
_CURRENCY_SUFFIX_RE = re.compile(r"(?i)\s*(?:vn[dđ]|đồng|usd|₫|\$|€|¥)\s*$")
_SPACE_SEP_RE = re.compile(r"[\s\u00a0\u200b\ufeff]+")
_VALID_NUM_CHARS_RE = re.compile(r"^[0-9.,]+$")

_UNIT_MULTIPLIER: dict[CurrencyUnit, float | None] = {
    CurrencyUnit.VND: 1.0,
    CurrencyUnit.THOUSAND_VND: 1_000.0,
    CurrencyUnit.MILLION_VND: 1_000_000.0,
    CurrencyUnit.BILLION_VND: 1_000_000_000.0,
    CurrencyUnit.USD: None,
    CurrencyUnit.UNKNOWN: None,
}


def normalize_vi_text(text: str) -> str:
    """Canonicalize Vietnamese text (Unicode NFC, NBSP/dashes/whitespace, lowercase)."""
    nfc = unicodedata.normalize("NFC", text)
    cleaned = (
        nfc.replace("\u00a0", " ")
        .replace("\u200b", "")
        .replace("\ufeff", "")
        .replace("–", "-")
        .replace("—", "-")
        .replace("−", "-")
    )
    return " ".join(cleaned.strip().lower().split())


def infer_document_decimal_hint(raw_strings: Iterable[str]) -> DecimalHint | None:
    """Infer whether a document uses VN (`. ` thousands, `,` decimal) or EN convention."""
    vn_votes = 0
    en_votes = 0
    for raw in raw_strings:
        s = unicodedata.normalize("NFC", raw).strip().strip("()")
        s = _CURRENCY_SUFFIX_RE.sub("", s).strip()
        if (
            re.search(r"\d\.\d{3},\d+", s)
            or re.search(r"^\d+,\d{1,2}$", s)
            or re.search(r"^[-+]?\d{1,3}(?:\.\d{3}){2,}$", s)
        ):
            vn_votes += 1
        elif (
            re.search(r"\d,\d{3}\.\d+", s)
            or re.search(r"^\d+\.\d{1,2}$", s)
            or re.search(r"^[-+]?\d{1,3}(?:,\d{3}){2,}$", s)
        ):
            en_votes += 1
    if vn_votes > en_votes:
        return "vn"
    if en_votes > vn_votes:
        return "en"
    return None


def _disambiguate_separators(
    digits: str,
    currency_unit: CurrencyUnit,
    decimal_hint: DecimalHint | None,
) -> float | None:
    dot_count = digits.count(".")
    comma_count = digits.count(",")

    if dot_count > 0 and comma_count > 0:
        # Both separators present: rightmost separator is decimal, the other is thousands.
        if digits.rfind(".") > digits.rfind(","):
            normalized = digits.replace(",", "")
            if normalized.count(".") > 1:
                return None
            return float(normalized)
        normalized = digits.replace(".", "").replace(",", ".")
        if normalized.count(".") > 1:
            return None
        return float(normalized)

    if dot_count > 1:
        # Multiple dots -> Vietnamese thousand separators (e.g. "1.234.567")
        return float(digits.replace(".", ""))

    if comma_count > 1:
        # Multiple commas -> English thousand separators (e.g. "1,234,567")
        return float(digits.replace(",", ""))

    if dot_count == 1:
        left, right = digits.split(".")
        if len(right) != 3:
            return float(digits)
        # Single "." followed by exactly 3 digits
        if left in ("", "0"):
            return float(digits)
        if decimal_hint == "en":
            return float(digits)
        if (
            decimal_hint != "vn"
            and currency_unit == CurrencyUnit.BILLION_VND
            and len(left) <= 3
            and right != "000"
        ):
            return float(digits)
        return float(left + right)

    if comma_count == 1:
        left, right = digits.split(",")
        if len(right) != 3:
            return float(f"{left}.{right}")
        # Single "," followed by exactly 3 digits
        if left in ("", "0"):
            return float(f"{left}.{right}")
        if decimal_hint == "vn":
            return float(f"{left}.{right}")
        if (
            decimal_hint != "en"
            and currency_unit == CurrencyUnit.BILLION_VND
            and len(left) <= 3
            and right != "000"
        ):
            return float(f"{left}.{right}")
        return float(left + right)

    return float(digits)


def normalize_vn_number(
    raw: str | float | int | None,
    currency_unit: CurrencyUnit = CurrencyUnit.VND,
    *,
    decimal_hint: DecimalHint | None = None,
) -> float | None:
    """Parse Vietnamese/English formatted financial number strings into `float | None`.

    Distinguishes explicit zero (`"0"`, `"0,00"`) -> `0.0` from dash/blank (`"-"`, `"–"`, `""`)
    -> `None`. Handles parentheses negatives `(1.234.567)` -> `-1234567.0`.
    """
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        val = float(raw)
        return None if (math.isnan(val) or math.isinf(val)) else val

    text = unicodedata.normalize("NFC", raw)
    text = text.replace("\u00a0", " ").replace("\u200b", "").replace("\ufeff", "").strip()
    # Strip trailing currency suffixes BEFORE checking outer parentheses (e.g. "(15.000) VNĐ")
    text = _CURRENCY_SUFFIX_RE.sub("", text).strip()
    lower = text.lower().replace("–", "-").replace("—", "-").replace("−", "-")
    if lower in _NULL_MARKERS:
        return None

    is_negative = False
    if text.startswith("-(") and text.endswith(")"):
        is_negative = True
        text = text[2:-1].strip()
    elif text.startswith("(") and text.endswith(")"):
        is_negative = True
        text = text[1:-1].strip()

    # Strip any currency suffix that appeared inside parentheses (e.g. "(15.000 VNĐ)")
    text = _CURRENCY_SUFFIX_RE.sub("", text).strip()
    text = text.replace("–", "-").replace("—", "-").replace("−", "-")

    if text.lower() in _NULL_MARKERS:
        return None

    # Handle leading or trailing sign
    if text.startswith("-"):
        is_negative = not is_negative
        text = text[1:].strip()
    elif text.startswith("+"):
        text = text[1:].strip()
    elif text.endswith("-"):
        is_negative = not is_negative
        text = text[:-1].strip()

    # Remove spaces used as thousand separators (e.g. "1 234 567,89")
    compact = _SPACE_SEP_RE.sub("", text)
    if not compact or not _VALID_NUM_CHARS_RE.match(compact):
        return None
    # Reject bare punctuation like "." or ","
    if not any(ch.isdigit() for ch in compact):
        return None

    try:
        parsed = _disambiguate_separators(compact, currency_unit, decimal_hint)
    except ValueError:
        return None

    if parsed is None or math.isnan(parsed) or math.isinf(parsed):
        return None
    if parsed == 0.0:
        return 0.0
    return -parsed if is_negative else parsed


def canonicalize_to_vnd(value: float | None, unit: CurrencyUnit) -> float | None:
    """Scale a numeric figure to base VND when unit is a VND multiplier; else return raw."""
    if value is None:
        return None
    factor = _UNIT_MULTIPLIER.get(unit)
    if factor is None:
        return value
    return value * factor
