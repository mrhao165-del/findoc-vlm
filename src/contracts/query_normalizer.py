"""Deterministic QueryNormalizer with anti-collision rules for VN stock tickers."""

from __future__ import annotations

import json
import re
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from src.contracts.constants import AMBIGUOUS_TICKERS

DEFAULT_ALIAS_PATH = Path(__file__).resolve().parents[2] / "configs" / "vn_tickers_aliases.json"

# Currency / unit phrases where "VND" or "VNĐ" MUST NOT be interpreted as VNDirect ticker
_UNIT_CONTEXT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"(?i)(?:\b\d[\d.,]*|\btỷ|\btriệu|\bnghìn|\bngàn|\bđồng|\bđơn\s+vị\s*:?|"
        r"\btheo|\btính\s+theo|\btính\s+bằng|\bbằng)\s+vn[dđ](?!\w)"
    ),
    re.compile(r"(?i)\(\s*vn[dđ]\s*\)"),
    re.compile(r"(?i)/\s*vn[dđ](?!\w)"),
)

# Executive title pattern so "CEO của Hòa Phát" is never mistaken for CEO Group ticker
_EXECUTIVE_CEO_PATTERN = re.compile(r"(?i)\bceo\s+(?:của|tại|ở|công\s+ty|tập\s+đoàn|ngân\s+hàng)\b")

# Explicit Vietnamese/English ticker cue words preceding a 3-letter ticker
_TICKER_CUE_PATTERN = re.compile(
    r"(?i)(?:(?<!\w)(?:mã|cổ\s+phiếu|cp|ctcp|công\s+ty|tập\s+đoàn|ticker)\s+)([A-Za-z]{3})(?!\w)"
)

# Financial context keywords validating uppercase ambiguous non-VND tickers (e.g. "GAS")
_FINANCIAL_CONTEXT_PATTERN = re.compile(
    r"(?i)(?:doanh\s+thu|lợi\s+nhuận|tài\s+sản|nguồn\s+vốn|báo\s+cáo|bctc|kết\s+quả\s+kinh\s+doanh|"
    r"cân\s+đối|lưu\s+chuyển|nợ\s+phải\s+trả|vốn\s+chủ\s+sở\s+hữu|cổ\s+tức|\beps\b|\broe\b|"
    r"revenue|profit|assets|balance\s+sheet|cash\s+flow|equity)"
)

_YEAR_PATTERN = re.compile(r"(?<!\d)(199\d|20[0-3]\d)(?!\d)")
_QUARTER_PATTERN = re.compile(r"(?i)(?<!\w)(?:q|quý\s*)([1-4])(?!\d)")
_UPPERCASE_3LETTER_PATTERN = re.compile(r"(?<![A-Za-z0-9_])([A-Z]{3})(?![A-Za-z0-9_])")


class NormalizedQuery(BaseModel):
    model_config = ConfigDict(extra="forbid")

    raw_query: str
    normalized_text: str
    tickers: list[str] = Field(
        default_factory=list, description="Sorted unique 3-letter VN tickers, e.g. ['HPG', 'VNM']"
    )
    years: list[int] = Field(
        default_factory=list, description="Sorted unique fiscal years extracted"
    )
    quarters: list[str] = Field(
        default_factory=list, description="Sorted unique quarters, e.g. ['Q4']"
    )
    cache_bypass: bool = Field(
        default=False,
        description="True when len(tickers) != 1 OR len(years) > 1 OR len(quarters) > 1",
    )
    cache_scope_key: str = Field(
        default="UNSCOPED",
        description="Deterministic scope tag, e.g. 'VNM:2024:ocr' or 'BYPASS'",
    )

    @property
    def fiscal_year_tag(self) -> str:
        """Explicit non-empty RediSearch TAG for fiscal_year (`'2024'` or `'ANY'`)."""
        return str(self.years[0]) if len(self.years) == 1 else "ANY"

    @property
    def fiscal_quarter_tag(self) -> str:
        """Explicit non-empty RediSearch TAG for fiscal_quarter (`'Q1'..'Q4'` or `'ANY'`)."""
        return self.quarters[0] if len(self.quarters) == 1 else "ANY"


class QueryNormalizer:
    """Deterministic query normalizer running BEFORE Redis Semantic Cache lookup."""

    def __init__(self, alias_map: dict[str, list[str]] | None = None) -> None:
        raw_map = alias_map if alias_map is not None else self._load_default_aliases()
        self._known_tickers: set[str] = {k.upper() for k in raw_map}
        # Precompile longest-alias-first patterns for exact Unicode word-boundary matching
        alias_pairs: list[tuple[str, str]] = []
        for ticker, aliases in raw_map.items():
            ticker_upper = ticker.upper()
            for alias in aliases:
                cleaned = " ".join(alias.strip().lower().split())
                if cleaned:
                    alias_pairs.append((cleaned, ticker_upper))
        alias_pairs.sort(key=lambda item: len(item[0]), reverse=True)
        self._alias_patterns: list[tuple[re.Pattern[str], str]] = [
            (re.compile(rf"(?i)(?<!\w){re.escape(alias)}(?!\w)"), ticker)
            for alias, ticker in alias_pairs
        ]

    @staticmethod
    def _load_default_aliases() -> dict[str, list[str]]:
        if not DEFAULT_ALIAS_PATH.exists():
            raise FileNotFoundError(
                f"Ticker alias dictionary missing at {DEFAULT_ALIAS_PATH}. "
                "Cannot initialize QueryNormalizer without configs/vn_tickers_aliases.json."
            )
        with DEFAULT_ALIAS_PATH.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        if not isinstance(data, dict):
            raise ValueError("vn_tickers_aliases.json must map ticker strings to alias lists")
        return {str(k): [str(a) for a in v] for k, v in data.items()}

    @staticmethod
    def _mask_spans(text: str, pattern: re.Pattern[str]) -> str:
        return pattern.sub(lambda m: " " * len(m.group(0)), text)

    def canonicalize_for_embedding(self, text: str) -> str:
        """Replace matched company aliases with canonical 3-letter tickers for embedding parity.

        Boosts Vietnamese alias paraphrases (e.g. 'Vinamilk' vs 'VNM', 'Hòa Phát' vs 'HPG')
        from ~0.76 to ~0.97+ cosine in BGE-M3 without extra ONNX calls or schema drift.
        """
        out = " ".join(text.strip().split())
        for alias_pat, ticker in self._alias_patterns:
            if alias_pat.search(out):
                out = alias_pat.sub(ticker, out)
        return " ".join(out.split())

    def normalize(
        self,
        raw_query: str,
        *,
        pipeline: str = "ocr",
        explicit_ticker: str | None = None,
        explicit_year: int | None = None,
    ) -> NormalizedQuery:
        normalized_text = " ".join(raw_query.strip().split())
        found_tickers: set[str] = set()

        # Working buffer: mask matched/blocked spans to prevent false sub-token collisions
        working = normalized_text

        # Step 1: Apply unit_context_blocklist (e.g. "tỷ VND") & executive "CEO của ..."
        for block_pat in _UNIT_CONTEXT_PATTERNS:
            working = self._mask_spans(working, block_pat)
        working = self._mask_spans(working, _EXECUTIVE_CEO_PATTERN)

        # Step 2: Longest-alias-first company name matching
        for alias_pat, ticker in self._alias_patterns:
            if alias_pat.search(working):
                found_tickers.add(ticker)
                working = self._mask_spans(working, alias_pat)

        # Step 3: Explicit ticker cues ("mã VNM", "cổ phiếu VND", "CTCP GAS", "ticker POW")
        for match in _TICKER_CUE_PATTERN.finditer(working):
            candidate = match.group(1).upper()
            if candidate in self._known_tickers:
                found_tickers.add(candidate)
        working = self._mask_spans(working, _TICKER_CUE_PATTERN)

        # Step 4: Standalone exact-UPPERCASE 3-letter tickers
        has_fin_context = bool(_FINANCIAL_CONTEXT_PATTERN.search(normalized_text))
        for match in _UPPERCASE_3LETTER_PATTERN.finditer(working):
            candidate = match.group(1)
            if candidate not in self._known_tickers:
                continue
            # "VND" standalone without alias/ticker cue is too risky (currency header);
            # other ambiguous tickers require explicit uppercase + financial context.
            if candidate in AMBIGUOUS_TICKERS and (candidate == "VND" or not has_fin_context):
                continue
            found_tickers.add(candidate)

        if explicit_ticker:
            cleaned_explicit = explicit_ticker.strip().upper()
            if cleaned_explicit:
                found_tickers.add(cleaned_explicit)

        years_set: set[int] = {int(y) for y in _YEAR_PATTERN.findall(normalized_text)}
        if explicit_year is not None:
            years_set.add(explicit_year)

        quarters_set: set[str] = {f"Q{q}" for q in _QUARTER_PATTERN.findall(normalized_text)}

        tickers_sorted = sorted(found_tickers)
        years_sorted = sorted(years_set)
        quarters_sorted = sorted(quarters_set)

        # Strict cache isolation: bypass on missing/multi-ticker or multi-period comparison
        cache_bypass = len(tickers_sorted) != 1 or len(years_sorted) > 1 or len(quarters_sorted) > 1
        if cache_bypass:
            scope_key = "BYPASS"
        else:
            year_tag = str(years_sorted[0]) if years_sorted else "ANY"
            scope_key = f"{tickers_sorted[0]}:{year_tag}:{pipeline}"

        return NormalizedQuery(
            raw_query=raw_query,
            normalized_text=normalized_text,
            tickers=tickers_sorted,
            years=years_sorted,
            quarters=quarters_sorted,
            cache_bypass=cache_bypass,
            cache_scope_key=scope_key,
        )
