"""Table-aware Markdown & HTML chunker preserving headers, units, and full tables."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from src.contracts.financial import StatementType

_TABLE_HTML_RE = re.compile(r"(<table>.*?</table>)", re.IGNORECASE | re.DOTALL)
_HEADING_RE = re.compile(r"^\s{0,3}(#{1,6})\s+(.+?)\s*$")
_PIPE_LINE_RE = re.compile(r"^\s*\|.*\|\s*$")
_UNIT_LINE_RE = re.compile(
    r"(?:đơn vị(?:\s*tính)?|don vi(?:\s*tinh)?|unit)\s*:|"
    r"(?:triệu đồng|trieu dong|tỷ đồng|ty dong|nghìn đồng|nghin dong|vnd|usd)",
    re.IGNORECASE,
)
_DEFAULT_MAX_CHARS = 2400


@dataclass(frozen=True, slots=True)
class ChunkBlock:
    """Atomic retrieval chunk emitted by table-aware splitter."""

    text: str
    has_table: bool
    statement_type: str


def _strip_accents(text: str) -> str:
    nfd = unicodedata.normalize("NFD", text.replace("đ", "d").replace("Đ", "D"))
    return "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn")


def detect_statement_type(text: str) -> str:
    """Classify Vietnamese financial page/chunk text into canonical `StatementType` value."""
    folded = " ".join(_strip_accents(text).lower().split())
    if not folded:
        return StatementType.OTHER.value

    if any(
        kw in folded
        for kw in (
            "bang can doi ke toan",
            "bao cao tinh hinh tai chinh",
            "tong cong tai san",
            "tong tai san co",
            "tong cong nguon von",
        )
    ):
        return StatementType.BALANCE_SHEET.value
    if any(
        kw in folded
        for kw in (
            "ket qua hoat dong kinh doanh",
            "bao cao ket qua kinh doanh",
            "doanh thu thuan",
            "loi nhuan gop",
            "lai thuan tu hoat dong",
        )
    ):
        return StatementType.INCOME_STATEMENT.value
    if any(
        kw in folded
        for kw in (
            "luu chuyen tien te",
            "luu chuyen tien thuan",
            "tien va tuong duong tien cuoi ky",
        )
    ):
        return StatementType.CASH_FLOW.value
    if any(kw in folded for kw in ("thuyet minh bao cao tai chinh", "thuyet minh")):
        return StatementType.FINANCIAL_NOTE.value
    if any(kw in folded for kw in ("hoa don", "receipt", "subtotal", "tax_price", "thanh tien")):
        return StatementType.INVOICE.value
    return StatementType.OTHER.value


def _split_markdown_pipe_tables(part: str) -> list[tuple[str, bool]]:
    lines = part.split("\n")
    out: list[tuple[str, bool]] = []
    prose_buf: list[str] = []
    table_buf: list[str] = []

    def flush_prose() -> None:
        if prose_buf:
            joined = "\n".join(prose_buf).strip()
            if joined:
                out.append((joined, False))
            prose_buf.clear()

    def flush_table() -> None:
        if table_buf:
            if len(table_buf) >= 2:
                out.append(("\n".join(table_buf).strip(), True))
            else:
                prose_buf.extend(table_buf)
            table_buf.clear()

    for line in lines:
        if _PIPE_LINE_RE.match(line):
            flush_prose()
            table_buf.append(line)
        else:
            if table_buf:
                flush_table()
            prose_buf.append(line)
    if table_buf:
        flush_table()
    flush_prose()
    return out


def _split_html_and_markdown_segments(text: str) -> list[tuple[str, bool]]:
    """Split text into `(segment_text, is_table)` without severing HTML or Markdown tables."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    html_parts = _TABLE_HTML_RE.split(normalized)
    segments: list[tuple[str, bool]] = []

    for part in html_parts:
        stripped = part.strip()
        if not stripped:
            continue
        low = stripped.lower()
        if low.startswith("<table>") and low.endswith("</table>"):
            segments.append((stripped, True))
        else:
            segments.extend(_split_markdown_pipe_tables(part))

    return segments


def _extract_heading_and_unit(
    prose: str, current_heading: str | None, current_unit: str | None
) -> tuple[str | None, str | None]:
    for raw_line in prose.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if _HEADING_RE.match(line) or (line.isupper() and 5 <= len(line) <= 120):
            current_heading = line
        if len(line) <= 140 and _UNIT_LINE_RE.search(line):
            current_unit = line
    return current_heading, current_unit


def _prepend_table_context(
    table_text: str,
    prefix_parts: list[str],
    heading: str | None,
    unit_line: str | None,
) -> str:
    combined_head = "\n".join(prefix_parts)
    extra_ctx: list[str] = []
    if heading and heading not in combined_head and heading not in table_text:
        extra_ctx.append(heading)
    if unit_line and unit_line not in combined_head and unit_line not in table_text:
        extra_ctx.append(unit_line)
    parts = [*extra_ctx, *prefix_parts, table_text]
    return "\n\n".join(p for p in parts if p).strip()


def chunk_markdown_table_aware(
    text: str,
    *,
    max_chars: int = _DEFAULT_MAX_CHARS,
) -> list[ChunkBlock]:
    """Chunk Markdown/OCR page preserving column headers, currency units, and full tables."""
    segments = _split_html_and_markdown_segments(text)
    if not segments:
        return []

    raw_chunks: list[tuple[str, bool]] = []
    prose_buf: list[str] = []
    prose_len = 0
    active_heading: str | None = None
    active_unit: str | None = None

    def flush_prose() -> None:
        nonlocal prose_len
        if prose_buf:
            joined = "\n\n".join(prose_buf).strip()
            if joined:
                raw_chunks.append((joined, False))
            prose_buf.clear()
            prose_len = 0

    for seg_text, is_table in segments:
        if is_table:
            if prose_buf and prose_len <= 250:
                attached = list(prose_buf)
                prose_buf.clear()
                prose_len = 0
                raw_chunks.append(
                    (_prepend_table_context(seg_text, attached, active_heading, active_unit), True)
                )
            else:
                flush_prose()
                raw_chunks.append(
                    (_prepend_table_context(seg_text, [], active_heading, active_unit), True)
                )
            continue

        active_heading, active_unit = _extract_heading_and_unit(
            seg_text, active_heading, active_unit
        )
        for para in (p.strip() for p in seg_text.split("\n\n") if p.strip()):
            if prose_buf and prose_len + len(para) + 2 > max_chars:
                flush_prose()
            if len(para) > max_chars:
                flush_prose()
                for offset in range(0, len(para), max_chars):
                    raw_chunks.append((para[offset : offset + max_chars], False))
            else:
                prose_buf.append(para)
                prose_len += len(para) + 2

    flush_prose()

    doc_stmt = detect_statement_type(text)
    blocks: list[ChunkBlock] = []
    for chunk_text, has_tbl in raw_chunks:
        chunk_stmt = detect_statement_type(chunk_text)
        stmt = chunk_stmt if chunk_stmt != StatementType.OTHER.value else doc_stmt
        blocks.append(ChunkBlock(text=chunk_text, has_table=has_tbl, statement_type=stmt))
    return blocks
