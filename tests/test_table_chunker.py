"""Unit tests for table-aware Markdown & HTML chunker preserving headers and currency units."""

from __future__ import annotations

from src.ingestion.table_chunker import chunk_markdown_table_aware, detect_statement_type


def test_markdown_pipe_table_never_split_and_preserves_heading_and_unit() -> None:
    rows = "\n".join(
        f"| Khoản mục tài sản thứ {i} | {1000 + i}.000 | {900 + i}.000 |"
        for i in range(60)
    )
    doc = (
        "## BẢNG CÂN ĐỐI KẾ TOÁN HỢP NHẤT\n\n"
        "Đơn vị tính: triệu đồng\n\n"
        "Đây là đoạn giới thiệu ngắn trước bảng số liệu.\n\n"
        "| Chỉ tiêu | 31/12/2024 | 31/12/2023 |\n"
        "| :--- | ---: | ---: |\n"
        f"{rows}\n\n"
        "Ghi chú thuyết minh sau bảng được tách riêng thành đoạn văn bản.\n"
    )
    # Deliberately smaller than the 60-row Markdown table (> 3000 chars)
    chunks = chunk_markdown_table_aware(doc, max_chars=400)
    table_chunks = [c for c in chunks if c.has_table]
    assert len(table_chunks) == 1

    tbl = table_chunks[0].text
    assert "## BẢNG CÂN ĐỐI KẾ TOÁN HỢP NHẤT" in tbl
    assert "Đơn vị tính: triệu đồng" in tbl
    assert "| Khoản mục tài sản thứ 0 |" in tbl
    assert "| Khoản mục tài sản thứ 59 |" in tbl
    assert tbl.count("\n|") >= 61
    assert table_chunks[0].statement_type == "balance_sheet"


def test_html_table_preserved_intact_and_statement_types_detected() -> None:
    html_doc = (
        "BÁO CÁO KẾT QUẢ HOẠT ĐỘNG KINH DOANH\n\n"
        "Đơn vị: VND\n\n"
        "<table><tr><th>Chỉ tiêu</th><th>2024</th></tr>"
        + "".join(f"<tr><td>Doanh thu mục {i}</td><td>{i * 100}</td></tr>" for i in range(45))
        + "</table>"
    )
    chunks = chunk_markdown_table_aware(html_doc, max_chars=250)
    table_chunks = [c for c in chunks if c.has_table]
    assert len(table_chunks) == 1
    assert "<table>" in table_chunks[0].text and "</table>" in table_chunks[0].text
    assert "Đơn vị: VND" in table_chunks[0].text
    assert table_chunks[0].statement_type == "income_statement"

    assert detect_statement_type("Lưu chuyển tiền thuần từ hoạt động kinh doanh") == "cash_flow"
    assert detect_statement_type("Thuyết minh báo cáo tài chính hợp nhất") == "financial_note"
    assert detect_statement_type("Đoạn văn không liên quan") == "other"


def test_prose_only_splits_respect_max_chars() -> None:
    prose = "\n\n".join(f"Đoạn văn thứ {i}: " + ("abc " * 40) for i in range(6))
    chunks = chunk_markdown_table_aware(prose, max_chars=300)
    assert len(chunks) >= 3
    assert all(not c.has_table for c in chunks)
    assert all(len(c.text) <= 300 for c in chunks)
