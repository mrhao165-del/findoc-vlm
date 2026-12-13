"""Deterministic geometric reconstructor for WuanHP/VietFinTab (Pascal VOC XML + OCR JSON)."""

from __future__ import annotations

import html
import re
import statistics
import unicodedata
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from typing import Any

from src.contracts.financial import (
    CurrencyUnit,
    FinancialExtraction,
    FinancialLineItem,
    ReportedTotals,
    StatementType,
)
from src.eval.vn_number_normalizer import (
    infer_document_decimal_hint,
    normalize_vi_text,
    normalize_vn_number,
)

# Canonical ticker mapping preventing split leakage across historical vs current symbols
VIETFINTAB_TICKER_ALIASES: dict[str, str] = {
    "MB": "MBB",
    "VIN": "VIC",
    "VTB": "CTG",
}

_DATE_OR_PERIOD_RE = re.compile(
    r"(?i)(?:\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|năm\s*(?:nay|trước|\d{4})|\b20\d{2}\b|"
    r"quý\s*[1-4]|cuối\s*(?:năm|kỳ)|đầu\s*(?:năm|kỳ)|số\s*(?:cuối|đầu)|kỳ\s*(?:này|trước))"
)
_NUMERIC_TOKEN_RE = re.compile(r"^\(?[-+]?\d[\d.,\s]*\)?$|^[-\u2013\u2014]+$")
_WAS_CODE_RE = re.compile(r"^\d{2,4}[A-Za-z]?$")
_INDEX_MARKER_RE = re.compile(r"^(?:[IVXLCivxlc]{1,5}|[A-Za-z]|\d{1,4})[.)]?$")
_FOOTNOTE_SUFFIX_RE = re.compile(r"(?:\s*\(\*+\)|\s+\d{1,2})+$")
_FULL_DATE_RE = re.compile(r"(\d{1,2})[./-](\d{1,2})[./-](20\d{2}|19\d{2})")
_YEAR_4D_RE = re.compile(r"\b(20\d{2}|19\d{2})\b")


def _ascii_fold(text: str) -> str:
    """Fold Vietnamese accents & strip trailing footnote markers for resilient total matching."""
    nfd = unicodedata.normalize("NFD", text)
    stripped = "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn")
    folded = stripped.replace("đ", "d").replace("Đ", "D").lower()
    folded = " ".join(folded.strip().split())
    return _FOOTNOTE_SUFFIX_RE.sub("", folded).strip()


@dataclass(frozen=True)
class _BBox:
    xmin: float
    ymin: float
    xmax: float
    ymax: float

    @property
    def cx(self) -> float:
        return 0.5 * (self.xmin + self.xmax)

    @property
    def cy(self) -> float:
        return 0.5 * (self.ymin + self.ymax)

    def intersection_area(self, other: _BBox) -> float:
        ix1 = max(self.xmin, other.xmin)
        iy1 = max(self.ymin, other.ymin)
        ix2 = min(self.xmax, other.xmax)
        iy2 = min(self.ymax, other.ymax)
        if ix2 <= ix1 or iy2 <= iy1:
            return 0.0
        return (ix2 - ix1) * (iy2 - iy1)

    def contains_center(self, other: _BBox) -> bool:
        return self.xmin <= other.cx <= self.xmax and self.ymin <= other.cy <= self.ymax


def canonicalize_ticker(raw_ticker: str | None) -> str | None:
    if not raw_ticker or not raw_ticker.strip():
        return None
    upper = raw_ticker.strip().upper()
    return VIETFINTAB_TICKER_ALIASES.get(upper, upper)


def _parse_voc_boxes(xml_text: str) -> tuple[list[_BBox], list[_BBox], list[_BBox], list[_BBox]]:
    root = ET.fromstring(xml_text)
    rows: list[_BBox] = []
    cols: list[_BBox] = []
    headers: list[_BBox] = []
    spans: list[_BBox] = []

    for obj in root.findall("object"):
        name = (obj.findtext("name") or "").strip().lower()
        bnd = obj.find("bndbox")
        if bnd is None:
            continue
        box = _BBox(
            xmin=float(bnd.findtext("xmin") or 0.0),
            ymin=float(bnd.findtext("ymin") or 0.0),
            xmax=float(bnd.findtext("xmax") or 0.0),
            ymax=float(bnd.findtext("ymax") or 0.0),
        )
        if name == "table row":
            rows.append(box)
        elif name == "table column":
            cols.append(box)
        elif name == "table column header":
            headers.append(box)
        elif name == "table spanning cell":
            spans.append(box)

    rows.sort(key=lambda b: (b.ymin, b.ymax))
    cols.sort(key=lambda b: (b.xmin, b.xmax))
    return rows, cols, headers, spans


def _detect_currency_unit(texts: list[str]) -> CurrencyUnit:
    joined = normalize_vi_text(" ".join(texts))
    if "tỷ đồng" in joined or "ty dong" in joined or "tỷ vnd" in joined:
        return CurrencyUnit.BILLION_VND
    if "triệu đồng" in joined or "trieu dong" in joined or "triệu vnd" in joined:
        return CurrencyUnit.MILLION_VND
    if "nghìn đồng" in joined or "ngàn đồng" in joined or "1.000 đ" in joined:
        return CurrencyUnit.THOUSAND_VND
    if "usd" in joined:
        return CurrencyUnit.USD
    if "vnd" in joined or "vnđ" in joined or "đồng" in joined:
        return CurrencyUnit.VND
    return CurrencyUnit.VND


def _detect_statement_type(texts: list[str]) -> StatementType:
    joined = _ascii_fold(" ".join(texts))
    if any(
        kw in joined
        for kw in (
            "tong cong tai san",
            "tong tai san co",
            "tai san ngan han",
            "tai san dai han",
            "tong cong nguon von",
            "tong no phai tra",
            "von chu so huu",
            "no phai tra",
        )
    ):
        return StatementType.BALANCE_SHEET
    if any(
        kw in joined
        for kw in (
            "doanh thu thuan",
            "gia von hang ban",
            "loi nhuan gop",
            "loi nhuan sau thue",
            "ket qua hoat dong kinh doanh",
        )
    ):
        return StatementType.INCOME_STATEMENT
    if any(
        kw in joined
        for kw in (
            "luu chuyen tien te",
            "tien va tuong duong tien dau ky",
            "tien va tuong duong tien cuoi ky",
            "hoat dong kinh doanh",
            "hoat dong dau tu",
        )
    ):
        return StatementType.CASH_FLOW
    return StatementType.FINANCIAL_NOTE


def _populate_reported_totals(
    items: list[FinancialLineItem],
    primary_period: str | None,
) -> ReportedTotals:
    """Populate `ReportedTotals` strictly from items belonging to `primary_period`."""
    if not primary_period:
        return ReportedTotals()
    totals: dict[str, float] = {}
    for item in items:
        if item.period_label != primary_period or item.value is None:
            continue
        folded = _ascii_fold(item.label_vi)
        code = (item.code or "").strip()

        if code == "270" or (
            folded
            in (
                "tong cong tai san",
                "tong tai san",
                "tong tai san co",
                "tong cong tai san co",
            )
            and "co dinh" not in folded
        ):
            totals.setdefault("total_assets", item.value)
        elif (
            code == "440"
            or folded
            in (
                "tong cong nguon von",
                "tong nguon von",
                "tong no phai tra va von chu so huu",
                "tong no phai trai va von chu so huu",
                "tong cong no phai tra va von chu so huu",
            )
            or (
                ("tong no phai tra" in folded or "tong no phai trai" in folded)
                and "von chu so huu" in folded
            )
        ):
            totals.setdefault("total_liabilities_and_equity", item.value)
        elif code == "100" or folded in (
            "a. tai san ngan han",
            "tai san ngan han",
            "tong tai san ngan han",
        ):
            totals.setdefault("total_current_assets", item.value)
        elif code == "200" or folded in (
            "b. tai san dai han",
            "tai san dai han",
            "tong tai san dai han",
        ):
            totals.setdefault("total_non_current_assets", item.value)
        elif code == "300" or folded in (
            "a. no phai tra",
            "c. no phai tra",
            "no phai tra",
            "tong no phai tra",
            "tong no phai trai",
        ):
            totals.setdefault("total_liabilities", item.value)
        elif code == "400" or folded in (
            "b. von chu so huu",
            "d. von chu so huu",
            "von chu so huu",
            "tong von chu so huu",
        ):
            totals.setdefault("total_equity", item.value)
        elif code == "10" or folded.startswith("doanh thu thuan"):
            totals.setdefault("net_revenue", item.value)
        elif code == "11" or folded.startswith("gia von hang ban"):
            totals.setdefault("cogs", item.value)
        elif code == "20" or folded.startswith("loi nhuan gop"):
            totals.setdefault("gross_profit", item.value)
        elif code == "60" or "tien va tuong duong tien dau ky" in folded:
            totals.setdefault("beginning_cash", item.value)
        elif code == "50" or "luu chuyen tien thuan trong ky" in folded:
            totals.setdefault("net_cash_change", item.value)
        elif code == "70" or "tien va tuong duong tien cuoi ky" in folded:
            totals.setdefault("ending_cash", item.value)
    return ReportedTotals(**totals)


def _join_cell_tokens(tokens: list[tuple[str, _BBox]]) -> str:
    if not tokens:
        return ""
    # Sort tokens by vertical line bucket (~14px tolerance), then left-to-right
    sorted_t = sorted(tokens, key=lambda t: (round(t[1].cy / 14.0), t[1].xmin))
    return " ".join(tok[0].strip() for tok in sorted_t if tok[0].strip())


def _detect_label_and_code_cols(
    grid: list[list[str]],
    header_end: int,
    n_rows: int,
    n_cols: int,
    col_headers: list[str],
) -> tuple[int, int | None]:
    """Detect whether col 0 is an index/Roman/STT column and col 1 holds Vietnamese labels."""
    label_col = 0
    code_col: int | None = None

    for c in range(n_cols):
        hdr_norm = normalize_vi_text(col_headers[c])
        if "mã" in hdr_norm and c > 0:
            code_col = c
            break

    if n_cols >= 3 and header_end < n_rows:
        c0_vals = [grid[r][0].strip() for r in range(header_end, n_rows) if grid[r][0].strip()]
        c1_vals = [grid[r][1].strip() for r in range(header_end, n_rows) if grid[r][1].strip()]
        if c0_vals and c1_vals:
            c0_med = statistics.median(len(v) for v in c0_vals)
            c1_med = statistics.median(len(v) for v in c1_vals)
            c0_idx_ratio = sum(1 for v in c0_vals if _INDEX_MARKER_RE.match(v)) / len(c0_vals)
            c1_has_alpha = sum(
                1 for v in c1_vals if any(ch.isalpha() for ch in v)
            ) / len(c1_vals)
            if (c0_med <= 4 or c0_idx_ratio >= 0.5) and c1_med > 5 and c1_has_alpha >= 0.5:
                label_col = 1
                vas_ratio = sum(1 for v in c0_vals if _WAS_CODE_RE.match(v)) / len(c0_vals)
                if code_col is None and vas_ratio >= 0.3:
                    code_col = 0

    return label_col, code_col


def _select_primary_period(
    value_cols: list[tuple[int, str]],
    fiscal_year: int | None,
) -> str | None:
    """Prefer current/closing period ('cuối năm', 'năm nay', or latest date) over opening."""
    if not value_cols:
        return str(fiscal_year) if fiscal_year else None

    def _score(item: tuple[int, str]) -> tuple[int, tuple[int, int, int], int]:
        col_idx, lbl = item
        folded = _ascii_fold(lbl)
        kw_score = 0
        if any(k in folded for k in ("cuoi nam", "cuoi ky", "nam nay", "ky nay", "hien tai")):
            kw_score += 1000
        if any(k in folded for k in ("dau nam", "dau ky", "nam truoc", "ky truoc")):
            kw_score -= 1000

        m_date = _FULL_DATE_RE.search(lbl)
        if m_date:
            d_val = (int(m_date.group(3)), int(m_date.group(2)), int(m_date.group(1)))
        else:
            m_yr = _YEAR_4D_RE.search(lbl)
            d_val = (int(m_yr.group(1)), 0, 0) if m_yr else (0, 0, 0)

        return (kw_score, d_val, -col_idx)

    return max(value_cols, key=_score)[1]


def reconstruct_vietfintab_sample(
    xml_text: str,
    ocr_json: dict[str, Any],
    meta: dict[str, Any],
) -> tuple[str, FinancialExtraction, str]:
    """Reconstruct ground-truth HTML `<table>`, `FinancialExtraction`, and `table_complexity`."""
    rows, cols, headers, spans = _parse_voc_boxes(xml_text)
    raw_ticker = str(meta.get("company", ""))
    ticker = canonicalize_ticker(raw_ticker)
    year_val = meta.get("year")
    fiscal_year = int(year_val) if isinstance(year_val, int) or (
        isinstance(year_val, str) and year_val.isdigit()
    ) else None
    quarter = str(meta.get("quarter") or "FY")
    fiscal_period = "FY" if quarter.upper() == "CN" else quarter.upper()

    if not rows or not cols:
        empty_ext = FinancialExtraction(
            company_ticker=ticker,
            fiscal_year=fiscal_year,
            fiscal_period=fiscal_period,
            statement_type=StatementType.OTHER,
            currency_unit=CurrencyUnit.VND,
            is_partial_table=True,
        )
        return "<table><tbody></tbody></table>", empty_ext, "simple"

    n_rows, n_cols = len(rows), len(cols)
    cell_tokens: list[list[list[tuple[str, _BBox]]]] = [
        [[] for _ in range(n_cols)] for _ in range(n_rows)
    ]

    for tok in ocr_json.get("ocr", []):
        txt = str(tok.get("text", "")).strip()
        bbox_raw = tok.get("bbox", [])
        if not txt or len(bbox_raw) != 4:
            continue
        t_box = _BBox(
            float(bbox_raw[0]),
            float(bbox_raw[1]),
            float(bbox_raw[2]),
            float(bbox_raw[3]),
        )
        best_r = max(range(n_rows), key=lambda r: rows[r].intersection_area(t_box))
        if rows[best_r].intersection_area(t_box) == 0.0:
            best_r = min(range(n_rows), key=lambda r: abs(rows[r].cy - t_box.cy))
        best_c = max(range(n_cols), key=lambda c: cols[c].intersection_area(t_box))
        if cols[best_c].intersection_area(t_box) == 0.0:
            best_c = min(range(n_cols), key=lambda c: abs(cols[c].cx - t_box.cx))
        cell_tokens[best_r][best_c].append((txt, t_box))

    grid: list[list[str]] = [
        [_join_cell_tokens(cell_tokens[r][c]) for c in range(n_cols)] for r in range(n_rows)
    ]

    # Identify header rows via explicit `table column header` overlap OR period cues
    header_row_indices: set[int] = set()
    for r in range(n_rows):
        row_area = max((rows[r].ymax - rows[r].ymin) * (rows[r].xmax - rows[r].xmin), 1.0)
        if any(rows[r].intersection_area(h) > 0.3 * row_area for h in headers):
            header_row_indices.add(r)
    if not header_row_indices:
        header_row_indices.add(0)
        if n_rows > 2 and (
            any(
                kw in normalize_vi_text(" ".join(grid[1]))
                for kw in ("vnd", "đồng", "thuyết minh", "mã", "năm", "202", "201")
            )
            and not any(_NUMERIC_TOKEN_RE.match(cell.strip()) for cell in grid[1] if cell.strip())
        ):
            header_row_indices.add(1)

    header_end = max(header_row_indices) + 1
    header_row_indices = set(range(header_end))
    complexity = "nested_or_scanned" if (spans or len(header_row_indices) >= 2) else "simple"

    # Track spanning cells for accurate HTML colspan/rowspan reconstruction
    span_anchor: dict[tuple[int, int], tuple[int, int]] = {}
    covered: set[tuple[int, int]] = set()
    for sp in spans:
        rs = [r for r in range(n_rows) if sp.ymin - 5 <= rows[r].cy <= sp.ymax + 5]
        cs = [c for c in range(n_cols) if sp.xmin - 5 <= cols[c].cx <= sp.xmax + 5]
        if rs and cs and (len(rs) > 1 or len(cs) > 1):
            r0, c0 = rs[0], cs[0]
            span_anchor[(r0, c0)] = (len(rs), len(cs))
            merged_texts = [grid[rr][cc] for rr in rs for cc in cs if grid[rr][cc]]
            grid[r0][c0] = " ".join(merged_texts)
            for rr in rs:
                for cc in cs:
                    if (rr, cc) != (r0, c0):
                        covered.add((rr, cc))

    # Build canonical HTML <table>
    thead_rows: list[str] = []
    tbody_rows: list[str] = []
    for r in range(n_rows):
        tag = "th" if r in header_row_indices else "td"
        cells_html: list[str] = []
        for c in range(n_cols):
            if (r, c) in covered:
                continue
            rspan, cspan = span_anchor.get((r, c), (1, 1))
            attrs = ""
            if rspan > 1:
                attrs += f' rowspan="{rspan}"'
            if cspan > 1:
                attrs += f' colspan="{cspan}"'
            cells_html.append(f"<{tag}{attrs}>{html.escape(grid[r][c])}</{tag}>")
        row_str = f"<tr>{''.join(cells_html)}</tr>"
        if r < header_end:
            thead_rows.append(row_str)
        else:
            tbody_rows.append(row_str)

    table_html = (
        "<table>"
        f"<thead>{''.join(thead_rows)}</thead>"
        f"<tbody>{''.join(tbody_rows)}</tbody>"
        "</table>"
    )

    # Identify column roles (label vs code vs note vs numeric value columns)
    all_header_cells = [grid[r][c] for r in range(header_end) for c in range(n_cols)]
    all_cells = [grid[r][c] for r in range(n_rows) for c in range(n_cols)]
    currency_unit = _detect_currency_unit(all_header_cells + [c for c in all_cells[:8]])
    statement_type = _detect_statement_type(all_cells)

    col_headers: list[str] = []
    for c in range(n_cols):
        parts = [grid[r][c].strip() for r in range(header_end) if grid[r][c].strip()]
        col_headers.append(" ".join(parts) if parts else f"col_{c}")

    label_col, code_col = _detect_label_and_code_cols(grid, header_end, n_rows, n_cols, col_headers)

    candidate_cols: list[tuple[int, str]] = []
    for c in range(n_cols):
        if c in (label_col, code_col):
            continue
        hdr_norm = normalize_vi_text(col_headers[c])
        if "mã" in hdr_norm or "thuyết minh" in hdr_norm:
            continue
        if label_col == 1 and c == 0:
            # Col 0 was an index/STT column, not a numeric value period column
            continue
        candidate_cols.append((c, col_headers[c]))

    # Infer decimal convention STRICTLY from numeric cells in candidate value columns
    val_col_cells = [
        grid[r][c].strip()
        for c, _ in candidate_cols
        for r in range(header_end, n_rows)
        if grid[r][c].strip()
    ]
    decimal_hint = infer_document_decimal_hint(val_col_cells)

    value_cols: list[tuple[int, str]] = []
    for c, hdr in candidate_cols:
        has_nums = any(
            normalize_vn_number(grid[r][c], currency_unit, decimal_hint=decimal_hint) is not None
            for r in range(header_end, n_rows)
        )
        if _DATE_OR_PERIOD_RE.search(hdr) or has_nums:
            period_lbl = hdr
            if period_lbl.startswith("col_") and fiscal_year:
                period_lbl = str(fiscal_year)
            value_cols.append((c, period_lbl))

    if not value_cols and candidate_cols:
        for c, hdr in candidate_cols:
            value_cols.append((c, hdr or str(fiscal_year or "current")))

    primary_period = _select_primary_period(value_cols, fiscal_year)

    line_items: list[FinancialLineItem] = []
    for r in range(header_end, n_rows):
        label = grid[r][label_col].strip()
        if not label:
            continue
        code_val = grid[r][code_col].strip() if code_col is not None else None
        if code_val and not _WAS_CODE_RE.match(code_val):
            code_val = code_val if len(code_val) <= 6 else None
        lbl_norm = normalize_vi_text(label)
        is_total = lbl_norm.startswith(("tổng", "cộng")) or "tổng cộng" in lbl_norm
        for c, period_lbl in value_cols:
            raw_cell = grid[r][c].strip()
            num = normalize_vn_number(raw_cell, currency_unit, decimal_hint=decimal_hint)
            if num is None and raw_cell in ("", "-", "–", "—"):
                # Keep explicit line item when row is meaningful and value blank
                pass
            line_items.append(
                FinancialLineItem(
                    code=code_val or None,
                    label_vi=label,
                    label_norm=lbl_norm,
                    period_label=period_lbl,
                    value=num,
                    is_total_row=is_total,
                )
            )

    reported_totals = _populate_reported_totals(line_items, primary_period)
    has_any_total = any(
        getattr(reported_totals, f) is not None for f in type(reported_totals).model_fields
    )

    extraction = FinancialExtraction(
        company_ticker=ticker,
        fiscal_year=fiscal_year,
        fiscal_period=fiscal_period,
        primary_period_label=primary_period,
        statement_type=statement_type,
        currency_unit=currency_unit,
        is_partial_table=not has_any_total,
        line_items=line_items,
        reported_totals=reported_totals,
    )
    return table_html, extraction, complexity
