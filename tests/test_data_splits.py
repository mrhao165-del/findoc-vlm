"""Unit tests for Anti-Leakage Group Split, Image Parity Resize, and Corpus B Table Chunker."""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

from src.contracts.constants import VLM_MAX_PIXELS, VLM_MIN_PIXELS
from src.data.group_split import (
    compute_group_id,
    deduplicate_records,
    run_group_split,
    verify_no_leakage,
)
from src.data.image_utils import smart_resize_for_vlm
from src.data.prepare_corpus_b import parse_extracted_pages, table_aware_chunk_page


def test_smart_resize_enforces_factor28_and_pixel_bounds() -> None:
    for orig_size in ((120, 80), (4000, 3000), (800, 600), (200, 3000)):
        img = Image.new("RGB", orig_size)
        out = smart_resize_for_vlm(img)
        assert out.width % 28 == 0
        assert out.height % 28 == 0
        area = out.width * out.height
        assert area <= VLM_MAX_PIXELS
        if orig_size[1] / orig_size[0] <= 10:
            assert area >= VLM_MIN_PIXELS


def test_group_split_zero_leakage_with_ticker_aliases_and_duplicate_hashes(tmp_path: Path) -> None:
    # MB and MBB MUST resolve to the same canonical group (`ticker:MBB`)
    assert compute_group_id({"company_ticker": "MB", "doc_id": "d1"}) == "ticker:MBB"
    assert compute_group_id({"company_ticker": "VIN", "doc_id": "d2"}) == "ticker:VIC"

    records = [
        {
            "record_id": "r_mb_1",
            "company_ticker": "MB",
            "doc_id": "MBB_2023",
            "image_sha256": "hash_mbb_1",
            "gt_extraction": {"statement_type": "balance_sheet", "currency_unit": "VND"},
        },
        {
            "record_id": "r_mbb_2",
            "company_ticker": "MBB",
            "doc_id": "MBB_2024",
            "image_sha256": "hash_mbb_2",
            "gt_extraction": None,  # Unlabeled PDF page for same bank must stay in same split!
        },
        {
            "record_id": "r_vnm_1",
            "company_ticker": "VNM",
            "doc_id": "VNM_2023",
            "image_sha256": "hash_vnm_1",
            "gt_extraction": {"statement_type": "balance_sheet", "currency_unit": "VND"},
        },
        {
            # Duplicate image hash under another label MUST be deduplicated before splitting
            "record_id": "r_vnm_dup",
            "company_ticker": "FPT",
            "doc_id": "FPT_DUP",
            "image_sha256": "hash_vnm_1",
            "gt_extraction": None,
        },
        {
            "record_id": "r_hpg_1",
            "company_ticker": "HPG",
            "doc_id": "HPG_2023",
            "image_sha256": "hash_hpg_1",
            "gt_extraction": {"statement_type": "income_statement", "currency_unit": "VND"},
        },
        {
            "record_id": "r_ssi_1",
            "company_ticker": "SSI",
            "doc_id": "SSI_2023",
            "image_sha256": "hash_ssi_1",
            "gt_extraction": {"statement_type": "income_statement", "currency_unit": "VND"},
        },
    ]

    deduped = deduplicate_records(records)
    assert len(deduped) == 5

    in_jsonl = tmp_path / "corpus_a.jsonl"
    in_jsonl.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")

    manifests = run_group_split(
        input_path=in_jsonl,
        output_dir=tmp_path / "splits",
        mode="smoke",
        seed=42,
    )
    leak = verify_no_leakage(manifests)
    assert leak["leakage_count"] == 0
    assert leak["group_overlap"] == 0
    assert leak["doc_overlap"] == 0
    assert leak["image_hash_overlap"] == 0
    assert manifests["train"]["labeled_count"] >= 1
    assert manifests["val"]["labeled_count"] >= 1
    assert manifests["test"]["labeled_count"] >= 1

    # Confirm both MB and MBB stayed together in the same split
    mbb_splits = [
        name
        for name, m in manifests.items()
        if any(r["record_id"] in ("r_mb_1", "r_mbb_2") for r in m["records"])
    ]
    assert len(mbb_splits) == 1


def test_corpus_b_page_splitter_and_table_aware_chunking() -> None:
    sample_txt = (
        "===== PAGE 1 =====\r\n"
        "BÁO CÁO TÀI CHÍNH\r\n\r\n"
        "===== PAGE 4 =====\r\n"
        "BẢNG CÂN ĐỐI KẾ TOÁN (Đơn vị: triệu đồng)\r\n\r\n"
        "<table><tr><td>Tài sản</td><td>1000</td></tr>"
        + "".join(f"<tr><td>Khoản mục {i}</td><td>{i * 10}</td></tr>" for i in range(60))
        + "</table>\r\n\r\n"
        "Ghi chú cuối trang.\r\n"
    )
    pages = list(parse_extracted_pages(sample_txt))
    assert [p[0] for p in pages] == [1, 4]

    chunks = table_aware_chunk_page(pages[1][1], max_chars=200)
    # Even though table exceeds max_chars=200, it MUST NOT be sliced mid-table!
    table_chunks = [c for c, has_tbl in chunks if has_tbl]
    assert len(table_chunks) == 1
    assert "<table>" in table_chunks[0] and "</table>" in table_chunks[0]
    assert "BẢNG CÂN ĐỐI KẾ TOÁN" in table_chunks[0]
