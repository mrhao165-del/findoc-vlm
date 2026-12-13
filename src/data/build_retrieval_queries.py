"""Stratified held-out 160-query benchmark builder (zero train overlap, anti-keyword bias)."""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from src.data.vietfintab_parser import canonicalize_ticker
from src.eval.vn_number_normalizer import normalize_vi_text
from src.ingestion.table_chunker import detect_statement_type

_ROMAN_OR_CODE_PREFIX_RE = re.compile(
    r"^\s*(?:[IVXLCDM]+\.|[A-Z]\.|[0-9]+(?:\.[0-9]+)*\.|\(?[a-z0-9]+\))\s*"
)
_PAREN_NOTE_RE = re.compile(r"\([^)]{1,40}\)")

_GENERIC_LABELS: frozenset[str] = frozenset(
    {
        "tong cong",
        "tổng cộng",
        "cộng",
        "cộng chung",
        "khác",
        "chi tiết khác",
        "tài sản khác",
        "nợ khác",
        "dưới 12 tháng",
        "trên 12 tháng",
        "từ 12 tháng trở lên",
        "từ 1 đến 5 năm",
        "bằng vnd",
        "bằng ngoại tệ",
        "số đầu năm",
        "số cuối năm",
        "số đầu kỳ",
        "số cuối kỳ",
        "ghi chú",
        "chỉ tiêu",
        "nội dung",
        "thuyết minh",
        "vnd",
    }
)

_STMT_LABELS_VI: dict[str, str] = {
    "balance_sheet": "bảng cân đối kế toán",
    "income_statement": "báo cáo kết quả kinh doanh",
    "cash_flow": "báo cáo lưu chuyển tiền tệ",
    "financial_note": "thuyết minh báo cáo tài chính",
    "invoice": "hóa đơn",
    "other": "báo cáo tài chính",
}

_QUERY_TEMPLATES: tuple[str, ...] = (
    "Trong {stmt_vi} năm {year} của {company}, "
    "giá trị chỉ tiêu {metric} tại kỳ {period} là bao nhiêu?",
    "Cho biết số liệu {metric} trên {stmt_vi} năm {year} của {company} (kỳ {period}).",
    "Tra cứu khoản mục {metric} trong {stmt_vi} năm {year} của doanh nghiệp {company}.",
    "{company} ghi nhận chỉ tiêu {metric} ở kỳ {period} trên {stmt_vi} năm {year} ở mức nào?",
)


def clean_metric_concept(raw_label: str) -> str | None:
    """Distill a concise financial concept without copying full noisy OCR strings."""
    cleaned = _ROMAN_OR_CODE_PREFIX_RE.sub("", raw_label.strip())
    cleaned = _PAREN_NOTE_RE.sub("", cleaned)
    cleaned = " ".join(cleaned.replace("–", " ").replace("-", " ").split()).strip(" .,:;")
    if len(cleaned) > 48:
        words = cleaned.split()
        truncated: list[str] = []
        for w in words:
            if sum(len(x) + 1 for x in truncated) + len(w) > 45:
                break
            truncated.append(w)
        cleaned = " ".join(truncated).strip(" .,:;")
    if len(cleaned) < 10:
        return None
    norm = normalize_vi_text(cleaned)
    if norm in _GENERIC_LABELS:
        return None
    if not any(ch.isalpha() for ch in norm):
        return None
    return cleaned


_UPPERCASE_ALIAS_TOKENS: frozenset[str] = frozenset(
    {
        "pv", "ssi", "fpt", "tpb", "vnm", "hpg", "vjc", "pvd", "pvs", "evf",
        "hag", "ctcp", "tmcp", "ceo", "ree", "dgc", "mwg", "vcb", "mbb", "acb",
        "vpb", "bid", "ctg", "stb", "tcb", "vhm", "vre", "sab", "plx", "pnj",
        "vnd", "pow", "bcm", "gvr", "fit", "pet", "tcm", "nav", "vip", "abs",
        "sam", "hot", "app",
    }
)


def _format_alias_display(alias: str) -> str:
    words = [
        w.upper() if w.lower() in _UPPERCASE_ALIAS_TOKENS else w.capitalize()
        for w in alias.split()
    ]
    return " ".join(words)


def _pick_company_display(
    ticker: str, aliases_map: dict[str, list[str]], rng: random.Random
) -> str:
    candidates = [ticker]
    for alias in aliases_map.get(ticker, []):
        if 3 <= len(alias) <= 32:
            candidates.append(_format_alias_display(alias))
    return rng.choice(candidates)


def build_stratified_queries(
    *,
    corpus_a_path: Path,
    train_manifest_path: Path,
    val_manifest_path: Path,
    test_manifest_path: Path,
    aliases_path: Path,
    per_stratum: int = 80,
    seed: int = 42,
) -> dict[str, Any]:
    """Construct `2 * per_stratum` held-out stratified Vietnamese retrieval queries."""
    rng = random.Random(seed)
    aliases_raw = json.loads(aliases_path.read_text(encoding="utf-8"))
    aliases_map = {str(k).upper(): [str(v) for v in vals] for k, vals in aliases_raw.items()}

    train_obj = json.loads(train_manifest_path.read_text(encoding="utf-8"))
    val_obj = json.loads(val_manifest_path.read_text(encoding="utf-8"))
    test_obj = json.loads(test_manifest_path.read_text(encoding="utf-8"))

    train_ids = {str(r["record_id"]) for r in train_obj.get("records", [])}
    held_out_records = list(test_obj.get("records", [])) + list(val_obj.get("records", []))

    all_corpus_records = [
        json.loads(line)
        for line in corpus_a_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    # Multi-relevant GT lookup across Corpus A held-out pool keyed by (ticker, year, metric)
    metric_index: dict[tuple[str, int, str], set[str]] = defaultdict(set)
    for rec in all_corpus_records:
        rec_id = str(rec["record_id"])
        if rec_id in train_ids:
            continue
        ext = rec.get("gt_extraction")
        if not isinstance(ext, dict):
            continue
        ticker = canonicalize_ticker(rec.get("company_ticker")) or ""
        year = int(rec["fiscal_year"]) if rec.get("fiscal_year") is not None else 0
        if not ticker or year <= 0:
            continue
        for item in ext.get("line_items", []):
            concept = clean_metric_concept(str(item.get("label_vi") or ""))
            if concept is None:
                continue
            metric_index[(ticker, year, normalize_vi_text(concept))].add(rec_id)

    candidates_by_complexity: dict[str, list[dict[str, Any]]] = {
        "simple": [],
        "nested_or_scanned": [],
    }
    for rec in held_out_records:
        if rec.get("source") != "WuanHP/VietFinTab":
            continue
        rec_id = str(rec["record_id"])
        if rec_id in train_ids:
            raise AssertionError(f"Leakage detected: {rec_id} appeared in train_manifest.json")
        ext = rec.get("gt_extraction")
        if not isinstance(ext, dict):
            continue
        complexity = str(rec.get("table_complexity") or "simple")
        if complexity not in candidates_by_complexity:
            continue
        ticker = canonicalize_ticker(rec.get("company_ticker")) or ""
        year = int(rec["fiscal_year"]) if rec.get("fiscal_year") is not None else 0
        if not ticker or year <= 0:
            continue

        stmt = str(ext.get("statement_type") or detect_statement_type(rec.get("gt_html") or ""))
        primary_period = str(ext.get("primary_period_label") or year)
        good_concepts: list[tuple[str, str]] = []
        seen_concepts: set[str] = set()
        for item in ext.get("line_items", []):
            val = item.get("value")
            if val is None:
                continue
            concept = clean_metric_concept(str(item.get("label_vi") or ""))
            if concept is None:
                continue
            c_norm = normalize_vi_text(concept)
            if c_norm in seen_concepts:
                continue
            seen_concepts.add(c_norm)
            period = str(item.get("period_label") or primary_period).strip() or str(year)
            good_concepts.append((concept, period))

        if not good_concepts:
            continue
        candidates_by_complexity[complexity].append(
            {
                "record": rec,
                "ticker": ticker,
                "year": year,
                "stmt": stmt,
                "concepts": good_concepts,
            }
        )

    queries: list[dict[str, Any]] = []
    q_idx = 0
    for complexity in ("simple", "nested_or_scanned"):
        pool = list(candidates_by_complexity[complexity])
        rng.shuffle(pool)
        # Round 1: pick 1 distinct query per held-out table; Round 2+: extra metrics if < target
        picked_for_stratum = 0
        seen_query_keys: set[tuple[str, str]] = set()
        concept_round = 0
        while picked_for_stratum < per_stratum and concept_round < 10:
            progressed = False
            for cand in pool:
                if picked_for_stratum >= per_stratum:
                    break
                concepts = cand["concepts"]
                if concept_round >= len(concepts):
                    continue
                rec = cand["record"]
                rec_id = str(rec["record_id"])
                metric, period = concepts[concept_round]
                m_norm = normalize_vi_text(metric)
                if (cand["ticker"], m_norm) in seen_query_keys:
                    continue
                seen_query_keys.add((cand["ticker"], m_norm))
                progressed = True

                relevant = sorted(
                    metric_index.get((cand["ticker"], cand["year"], m_norm), {rec_id})
                )
                stmt_vi = _STMT_LABELS_VI.get(cand["stmt"], "báo cáo tài chính")
                company_disp = _pick_company_display(cand["ticker"], aliases_map, rng)
                tmpl = _QUERY_TEMPLATES[q_idx % len(_QUERY_TEMPLATES)]
                q_text = tmpl.format(
                    stmt_vi=stmt_vi,
                    year=cand["year"],
                    company=company_disp,
                    metric=metric,
                    period=period,
                )
                q_idx += 1
                picked_for_stratum += 1
                queries.append(
                    {
                        "query_id": f"rq_{q_idx:04d}",
                        "query_text": q_text,
                        "difficulty": complexity,
                        "ticker": cand["ticker"],
                        "fiscal_year": cand["year"],
                        "statement_type": cand["stmt"],
                        "target_record_id": rec_id,
                        "relevant_record_ids": relevant,
                    }
                )
            if not progressed:
                break
            concept_round += 1

    # Hard assertion: zero train leakage & zero empty relevance sets
    all_rel_ids = {rid for q in queries for rid in q["relevant_record_ids"]}
    assert not (all_rel_ids & train_ids), "Train-set leakage detected in retrieval queries!"
    assert all(len(q["relevant_record_ids"]) >= 1 for q in queries), "Empty relevance set!"

    return {
        "seed": seed,
        "held_out_only": True,
        "simple_count": sum(1 for q in queries if q["difficulty"] == "simple"),
        "nested_or_scanned_count": sum(
            1 for q in queries if q["difficulty"] == "nested_or_scanned"
        ),
        "total_queries": len(queries),
        "queries": queries,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build 160 held-out stratified Vietnamese retrieval benchmark queries."
    )
    parser.add_argument(
        "--corpus-a", type=Path, default=Path("data/interim/corpus_a_records.jsonl")
    )
    parser.add_argument(
        "--train-manifest", type=Path, default=Path("data/processed/splits/train_manifest.json")
    )
    parser.add_argument(
        "--val-manifest", type=Path, default=Path("data/processed/splits/val_manifest.json")
    )
    parser.add_argument(
        "--test-manifest", type=Path, default=Path("data/processed/splits/test_manifest.json")
    )
    parser.add_argument(
        "--aliases", type=Path, default=Path("configs/vn_tickers_aliases.json")
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/processed/splits/retrieval_eval_queries.json"),
    )
    parser.add_argument("--per-stratum", type=int, default=80)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    payload = build_stratified_queries(
        corpus_a_path=args.corpus_a,
        train_manifest_path=args.train_manifest,
        val_manifest_path=args.val_manifest,
        test_manifest_path=args.test_manifest,
        aliases_path=args.aliases,
        per_stratum=args.per_stratum,
        seed=args.seed,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"Built held-out retrieval queries -> {args.output}: "
        f"total={payload['total_queries']} "
        f"(simple={payload['simple_count']}, nested={payload['nested_or_scanned_count']})"
    )


if __name__ == "__main__":
    main()
