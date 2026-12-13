"""PubTabNet-standard TEDS (Tree-Edit-Distance-based Similarity) using `apted`."""

from __future__ import annotations

import html
from dataclasses import dataclass, field
from html.parser import HTMLParser
from typing import Any

from apted import APTED, Config  # type: ignore[import-untyped]
from pydantic import BaseModel, ConfigDict

from src.contracts.financial import FinancialExtraction
from src.eval.vn_number_normalizer import normalize_vi_text


class TEDSResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    teds_struct: float
    teds_full: float


@dataclass
class _TableNode:
    tag: str
    colspan: int = 1
    rowspan: int = 1
    text: str = ""
    children: list[_TableNode] = field(default_factory=list)

    @property
    def size(self) -> int:
        return 1 + sum(c.size for c in self.children)


_KEEP_TAGS: frozenset[str] = frozenset({"table", "thead", "tbody", "tr", "td", "th"})
_TEXT_TAGS: frozenset[str] = frozenset({"td", "th"})


class _TableHTMLParser(HTMLParser):
    """Lightweight HTML table parser normalizing structure into `_TableNode` trees."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.root: _TableNode | None = None
        self._stack: list[_TableNode] = []
        self._text_buf: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t not in _KEEP_TAGS:
            return
        if t == "table" and self.root is not None:
            # Parse first outer table cleanly
            return
        attr_map = {k.lower(): (v or "") for k, v in attrs}
        colspan = self._parse_span(attr_map.get("colspan"))
        rowspan = self._parse_span(attr_map.get("rowspan"))
        node = _TableNode(tag=t, colspan=colspan, rowspan=rowspan)
        if self._stack:
            self._stack[-1].children.append(node)
        elif t == "table":
            self.root = node
        self._stack.append(node)
        if t in _TEXT_TAGS:
            self._text_buf = []

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t not in _KEEP_TAGS or not self._stack:
            return
        # Unwind safely even on imperfect HTML
        while self._stack:
            top = self._stack.pop()
            if top.tag in _TEXT_TAGS and self._text_buf:
                top.text = normalize_vi_text(" ".join(self._text_buf))
                self._text_buf = []
            if top.tag == t:
                break

    def handle_data(self, data: str) -> None:
        if self._stack and self._stack[-1].tag in _TEXT_TAGS:
            stripped = data.strip()
            if stripped:
                self._text_buf.append(stripped)

    @staticmethod
    def _parse_span(raw: str | None) -> int:
        if not raw:
            return 1
        try:
            val = int(raw.strip())
            return max(1, val)
        except ValueError:
            return 1


def _parse_table_tree(table_html: str) -> _TableNode | None:
    if not table_html or "<table" not in table_html.lower():
        return None
    parser = _TableHTMLParser()
    parser.feed(table_html)
    parser.close()
    return parser.root


def _levenshtein_distance(a: str, b: str) -> int:
    """Exact Myers bit-parallel Levenshtein distance (orders of magnitude faster in Python)."""
    if a == b:
        return 0
    la, lb = len(a), len(b)
    if la == 0:
        return lb
    if lb == 0:
        return la
    if la < lb:
        a, b = b, a
        la, lb = lb, la

    # Build character bitmasks over the shorter string `b`
    peq: dict[str, int] = {}
    for idx, ch in enumerate(b):
        peq[ch] = peq.get(ch, 0) | (1 << idx)

    mask = (1 << lb) - 1
    vp = mask
    vn = 0
    score = lb
    high_bit = 1 << (lb - 1)

    for ch in a:
        eq = peq.get(ch, 0)
        xv = eq | vn
        xh = (((eq & vp) + vp) ^ vp) | eq
        ph = vn | (~(xh | vp) & mask)
        mh = vp & xh

        if ph & high_bit:
            score += 1
        elif mh & high_bit:
            score -= 1

        ph = ((ph << 1) | 1) & mask
        mh = (mh << 1) & mask
        vp = mh | (~(xv | ph) & mask)
        vn = ph & xv

    return score


class _TEDSConfig(Config):  # type: ignore[misc]
    """Custom APTED cost model preserving float distances (`valuecls = float`) with memoization."""

    valuecls = float

    def __init__(self, *, struct_only: bool) -> None:
        super().__init__()
        self.struct_only = struct_only
        self._text_cost_cache: dict[tuple[str, str], float] = {}

    def delete(self, node: _TableNode) -> float:
        return 1.0

    def insert(self, node: _TableNode) -> float:
        return 1.0

    def rename(self, node1: _TableNode, node2: _TableNode) -> float:
        if (node1.tag, node1.colspan, node1.rowspan) != (
            node2.tag,
            node2.colspan,
            node2.rowspan,
        ):
            return 1.0
        if self.struct_only or node1.tag not in _TEXT_TAGS:
            return 0.0
        t1, t2 = node1.text, node2.text
        if t1 == t2:
            return 0.0
        max_len = max(len(t1), len(t2))
        if max_len == 0:
            return 0.0
        pair = (t1, t2) if t1 <= t2 else (t2, t1)
        cached = self._text_cost_cache.get(pair)
        if cached is not None:
            return cached
        cost = _levenshtein_distance(t1, t2) / float(max_len)
        self._text_cost_cache[pair] = cost
        return cost

    def children(self, node: Any) -> list[_TableNode]:
        children_list: list[_TableNode] = node.children
        return children_list


def compute_teds(pred_html: str, gt_html: str) -> TEDSResult:
    """Compute PubTabNet TEDS-Struct and TEDS-Full between predicted and ground-truth tables."""
    if pred_html == gt_html:
        return TEDSResult(teds_struct=1.0, teds_full=1.0)

    pred_tree = _parse_table_tree(pred_html)
    gt_tree = _parse_table_tree(gt_html)

    if pred_tree is None and gt_tree is None:
        return TEDSResult(teds_struct=1.0, teds_full=1.0)
    if pred_tree is None or gt_tree is None:
        return TEDSResult(teds_struct=0.0, teds_full=0.0)

    max_nodes = float(max(pred_tree.size, gt_tree.size))
    if max_nodes == 0.0:
        return TEDSResult(teds_struct=1.0, teds_full=1.0)

    dist_struct = float(
        APTED(pred_tree, gt_tree, _TEDSConfig(struct_only=True)).compute_edit_distance()
    )
    dist_full = float(
        APTED(pred_tree, gt_tree, _TEDSConfig(struct_only=False)).compute_edit_distance()
    )

    teds_struct = max(0.0, min(1.0, 1.0 - dist_struct / max_nodes))
    teds_full = max(0.0, min(1.0, 1.0 - dist_full / max_nodes))
    return TEDSResult(teds_struct=round(teds_struct, 6), teds_full=round(teds_full, 6))


def _format_cell_value(val: float | None) -> str:
    if val is None:
        return ""
    if val == int(val):
        return str(int(val))
    return f"{val:.4f}".rstrip("0").rstrip(".")


def extraction_to_html_table(extraction: FinancialExtraction) -> str:
    """Deterministically pivot `FinancialExtraction.line_items` into canonical HTML `<table>`."""
    if not extraction.line_items:
        return "<table><tbody></tbody></table>"

    periods: list[str] = []
    seen_periods: set[str] = set()
    rows_order: list[tuple[str, str]] = []
    seen_rows: set[tuple[str, str]] = set()
    cell_values: dict[tuple[tuple[str, str], str], str] = {}

    for item in extraction.line_items:
        norm_period = item.period_label.strip() or "default"
        if norm_period not in seen_periods:
            seen_periods.add(norm_period)
            periods.append(norm_period)

        row_key = ((item.code or "").strip(), item.label_vi.strip())
        if row_key not in seen_rows:
            seen_rows.add(row_key)
            rows_order.append(row_key)

        cell_values[(row_key, norm_period)] = _format_cell_value(item.value)

    has_codes = any(code for code, _ in rows_order)
    header_cells = []
    if has_codes:
        header_cells.append("<th>Mã số</th>")
    header_cells.append("<th>Chỉ tiêu</th>")
    for p in periods:
        header_cells.append(f"<th>{html.escape(p)}</th>")

    body_rows: list[str] = []
    for row_key in rows_order:
        code, label = row_key
        tds: list[str] = []
        if has_codes:
            tds.append(f"<td>{html.escape(code)}</td>")
        tds.append(f"<td>{html.escape(label)}</td>")
        for p in periods:
            tds.append(f"<td>{html.escape(cell_values.get((row_key, p), ''))}</td>")
        body_rows.append(f"<tr>{''.join(tds)}</tr>")

    return (
        "<table>"
        f"<thead><tr>{''.join(header_cells)}</tr></thead>"
        f"<tbody>{''.join(body_rows)}</tbody>"
        "</table>"
    )
