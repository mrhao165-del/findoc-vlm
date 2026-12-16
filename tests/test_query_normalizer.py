"""Unit tests for QueryNormalizer anti-collision rules and cache_bypass invariants."""

from __future__ import annotations

import pytest

from src.contracts import QueryNormalizer


@pytest.fixture(scope="module")
def normalizer() -> QueryNormalizer:
    return QueryNormalizer()


def test_vnd_currency_blocklist_does_not_collide_with_vndirect(
    normalizer: QueryNormalizer,
) -> None:
    res = normalizer.normalize("Doanh thu của Vinamilk tính theo tỷ VND là bao nhiêu?")
    assert res.tickers == ["VNM"]
    assert "VND" not in res.tickers
    assert res.cache_bypass is False
    assert res.cache_scope_key == "VNM:ANY:ocr"

    res2 = normalizer.normalize(
        "Lợi nhuận sau thuế quý 4 năm 2024 của Hòa Phát đạt 12.000 tỷ VND (đơn vị: triệu VNĐ)?"
    )
    assert res2.tickers == ["HPG"]
    assert res2.years == [2024]
    assert res2.quarters == ["Q4"]
    assert res2.cache_bypass is False
    assert res2.cache_scope_key == "HPG:2024:ocr"


def test_explicit_vndirect_alias_and_ticker_cue_still_match_vnd(
    normalizer: QueryNormalizer,
) -> None:
    res_alias = normalizer.normalize(
        "Báo cáo tài chính năm 2024 của VNDirect có tổng tài sản bao nhiêu?"
    )
    assert res_alias.tickers == ["VND"]
    assert res_alias.years == [2024]
    assert res_alias.cache_bypass is False
    assert res_alias.cache_scope_key == "VND:2024:ocr"

    res_cue = normalizer.normalize("Doanh thu năm 2024 của cổ phiếu VND tính theo tỷ VND?")
    assert res_cue.tickers == ["VND"]
    assert res_cue.cache_bypass is False


def test_ambiguous_lowercase_words_and_executive_ceo_never_match(
    normalizer: QueryNormalizer,
) -> None:
    res_eng = normalizer.normalize(
        "What is the net margin, gas price, and fit ratio for VNM in 2024?"
    )
    assert res_eng.tickers == ["VNM"]
    assert res_eng.cache_bypass is False

    res_ceo = normalizer.normalize("CEO của Hòa Phát năm 2024 phát biểu gì về doanh thu?")
    assert res_ceo.tickers == ["HPG"]
    assert "CEO" not in res_ceo.tickers
    assert res_ceo.cache_bypass is False


def test_uppercase_ambiguous_ticker_with_financial_context_matches(
    normalizer: QueryNormalizer,
) -> None:
    res = normalizer.normalize("Doanh thu và lợi nhuận sau thuế của GAS năm 2024 là bao nhiêu?")
    assert res.tickers == ["GAS"]
    assert res.years == [2024]
    assert res.cache_bypass is False
    assert res.cache_scope_key == "GAS:2024:ocr"


def test_multi_ticker_multi_year_and_unscoped_force_cache_bypass(
    normalizer: QueryNormalizer,
) -> None:
    multi_ticker = normalizer.normalize("So sánh doanh thu VNM và HPG năm 2024")
    assert multi_ticker.tickers == ["HPG", "VNM"]
    assert multi_ticker.cache_bypass is True
    assert multi_ticker.cache_scope_key == "BYPASS"

    multi_year = normalizer.normalize("So sánh doanh thu Vinamilk năm 2023 và 2024")
    assert multi_year.tickers == ["VNM"]
    assert multi_year.years == [2023, 2024]
    assert multi_year.cache_bypass is True
    assert multi_year.cache_scope_key == "BYPASS"

    unscoped = normalizer.normalize("Tổng tài sản toàn ngành ngân hàng năm 2024")
    assert unscoped.tickers == []
    assert unscoped.cache_bypass is True
    assert unscoped.cache_scope_key == "BYPASS"


def test_canonicalize_for_embedding_maps_aliases_without_touching_vnd_units(
    normalizer: QueryNormalizer,
) -> None:
    c1 = normalizer.canonicalize_for_embedding(
        "Doanh thu thuần năm 2024 của Vinamilk tính theo tỷ VND là bao nhiêu?"
    )
    assert "VNM" in c1
    assert "vinamilk" not in c1.lower()
    assert "tỷ VND" in c1

    c2 = normalizer.canonicalize_for_embedding(
        "Lợi nhuận gộp năm 2024 của Tập đoàn Hòa Phát đạt mức nào?"
    )
    assert "HPG" in c2
    assert "hòa phát" not in c2.lower()

