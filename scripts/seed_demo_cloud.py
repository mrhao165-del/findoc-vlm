"""Seed curated 300–500 VN30 financial pages to Qdrant Cloud (1 GB Free) & verify Redis Cloud.

Safety Guardrails (docs/03-infra-topology.md & docs/phases/phase-5-mlops-k8s.md):
  - Hard ceiling `--limit <= 500` pages (default 300): NEVER pushes 100K Corpus B to 1 GB Free.
  - Prioritizes flagship VN30 tickers (VNM, HPG, FPT, VCB, MBB, SSI, GAS, VND, ACB) and pages
    containing structured financial tables so Live Demo queries return crisp Vietnamese figures.
  - Enforces `VectorParams(on_disk=True)`, `on_disk_payload=True`, Scalar INT8 (`always_ram=True`).
  - Explicitly verifies Redis Cloud supports RediSearch (`FT.INFO` / `ensure_index()`) and fails
    fast if given Upstash Redis (which lacks `FT.CREATE`/`FT.SEARCH`).
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from scripts.seed_local_qdrant import (
    DEFAULT_CORPUS_A_OCR_CACHE,
    DEFAULT_CORPUS_A_RECORDS,
    enforce_scalar_int8_on_disk,
    verify_vn30_presence,
)
from src.contracts.constants import QDRANT_OCR_COLLECTION
from src.gateway.semantic_cache import RedisSemanticCache
from src.ingestion.table_chunker import chunk_markdown_table_aware
from src.vectorstore.bge_onnx_encoder import BgeM3OnnxEncoder
from src.vectorstore.qdrant_manager import OcrChunkPayload, QdrantManager

MAX_DEMO_PAGES = 500
DEFAULT_DEMO_PAGES = 300
FLAGSHIP_VN30_TICKERS: tuple[str, ...] = (
    "VNM",
    "HPG",
    "FPT",
    "VCB",
    "MBB",
    "SSI",
    "GAS",
    "VND",
    "ACB",
)


@dataclass(frozen=True, slots=True)
class CuratedDemoPage:
    """A single curated VN30 page selected for Qdrant Cloud 1 GB Free Tier demo."""

    record_id: str
    doc_id: str
    ticker: str
    fiscal_year: int
    page_num: int
    markdown: str
    has_table: bool


def validate_demo_page_limit(limit: int) -> int:
    """Enforce hard 1 GB Free Tier ceiling (`1 <= limit <= 500`)."""
    if limit < 1 or limit > MAX_DEMO_PAGES:
        raise ValueError(
            f"Demo page limit must be in [1, {MAX_DEMO_PAGES}] to stay strictly inside "
            f"Qdrant Cloud 1 GB Free Tier (got {limit}). NEVER push 100K Corpus B to Free Tier."
        )
    return limit


def select_curated_vn30_pages(
    *,
    records_path: Path = DEFAULT_CORPUS_A_RECORDS,
    ocr_cache_path: Path = DEFAULT_CORPUS_A_OCR_CACHE,
    limit: int = DEFAULT_DEMO_PAGES,
    priority_tickers: Sequence[str] = FLAGSHIP_VN30_TICKERS,
) -> list[CuratedDemoPage]:
    """Select a balanced, table-rich subset of VN30 pages using round-robin across tickers."""
    max_pages = validate_demo_page_limit(limit)
    if not records_path.is_file() or not ocr_cache_path.is_file():
        raise FileNotFoundError(
            f"Missing Corpus A artifacts: {records_path} or {ocr_cache_path}. "
            "Run Phase 2 ingestion/OCR cache first."
        )

    ocr_by_sha: dict[str, str] = {}
    ocr_by_rid: dict[str, str] = {}
    for line in ocr_cache_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        md = str(row.get("markdown") or "")
        if not md.strip():
            continue
        if row.get("image_sha256"):
            ocr_by_sha[str(row["image_sha256"])] = md
        if row.get("record_id"):
            ocr_by_rid[str(row["record_id"])] = md

    by_ticker: dict[str, list[CuratedDemoPage]] = defaultdict(list)
    seen_rids: set[str] = set()
    for line in records_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        rid = str(rec.get("record_id") or "")
        if not rid or rid in seen_rids:
            continue
        raw_tk = rec.get("company_ticker")
        if not raw_tk:
            continue
        ticker = str(raw_tk).strip().upper()
        sha = str(rec.get("image_sha256") or "")
        md = ocr_by_sha.get(sha) or ocr_by_rid.get(rid) or ""
        if not md.strip():
            continue

        seen_rids.add(rid)
        has_table = "|" in md and "---" in md
        by_ticker[ticker].append(
            CuratedDemoPage(
                record_id=rid,
                doc_id=str(rec.get("doc_id") or rid),
                ticker=ticker,
                fiscal_year=int(str(rec.get("fiscal_year") or 0)),
                page_num=int(str(rec.get("page_num") or 1)),
                markdown=md,
                has_table=has_table,
            )
        )

    # Sort each ticker's pages: table pages first, newer fiscal years first, earlier pages first
    for pages in by_ticker.values():
        pages.sort(key=lambda p: (not p.has_table, -p.fiscal_year, p.page_num, p.record_id))

    ordered_tickers: list[str] = [t.upper() for t in priority_tickers if t.upper() in by_ticker]
    for tk in sorted(by_ticker.keys()):
        if tk not in ordered_tickers:
            ordered_tickers.append(tk)

    # Round-robin pick prioritizing flagship tickers first, then remaining VN30 tickers
    selected: list[CuratedDemoPage] = []
    cursors: dict[str, int] = {tk: 0 for tk in ordered_tickers}
    priority_set = [t.upper() for t in priority_tickers if t.upper() in by_ticker]
    other_set = [t for t in ordered_tickers if t not in priority_set]

    def _round_robin(pool: Sequence[str], target_count: int) -> None:
        while len(selected) < target_count:
            progressed = False
            for tk in pool:
                if len(selected) >= target_count:
                    break
                idx = cursors[tk]
                if idx < len(by_ticker[tk]):
                    selected.append(by_ticker[tk][idx])
                    cursors[tk] = idx + 1
                    progressed = True
            if not progressed:
                break

    # Guarantee ~75% slots go to the 9 flagship demo tickers (VNM, HPG, FPT, VCB, ...)
    priority_quota = min(max_pages, max(len(priority_set) * 15, int(max_pages * 0.75)))
    _round_robin(priority_set, priority_quota)
    _round_robin(other_set, max_pages)
    _round_robin(priority_set, max_pages)
    return selected


def build_demo_chunks(
    pages: Sequence[CuratedDemoPage], *, max_chars: int = 2400
) -> list[tuple[str, str, OcrChunkPayload]]:
    """Chunk curated VN30 pages into table-aware Markdown payloads ready for BGE-M3 encoding."""
    items: list[tuple[str, str, OcrChunkPayload]] = []
    for page in pages:
        blocks = chunk_markdown_table_aware(page.markdown, max_chars=max_chars)
        for c_idx, blk in enumerate(blocks):
            payload = OcrChunkPayload(
                doc_id=page.doc_id,
                ticker=page.ticker,
                fiscal_year=page.fiscal_year,
                page_num=page.page_num,
                chunk_index=c_idx,
                pipeline_type="ocr",
                has_table=blk.has_table,
                statement_type=blk.statement_type,
                text_markdown=blk.text,
                record_id=page.record_id,
                table_complexity="unknown",
            )
            items.append((f"demo::{page.record_id}::c{c_idx}", blk.text, payload))
    return items


def verify_redis_cloud_redisearch(redis_url: str) -> dict[str, Any]:
    """Verify Redis Cloud connectivity and RediSearch (`FT.CREATE`/`FT.INFO`) support.

    Explicitly rejects Upstash Redis or plain Redis instances lacking RediSearch.
    """
    clean_url = redis_url.strip()
    if not clean_url:
        raise ValueError("REDIS_CLOUD_URL / --redis-url is required to initialize Semantic Cache.")
    if "upstash.io" in clean_url.lower():
        raise RuntimeError(
            "Upstash Redis is unsupported because it lacks the RediSearch module "
            "(`FT.CREATE`/`FT.SEARCH`). Use Redis Cloud Essentials (30 MB Free Tier) "
            "with RediSearch enabled."
        )
    cache = RedisSemanticCache.from_url(clean_url)
    if not cache.ping():
        raise RuntimeError("Redis Cloud PING failed; verify REDIS_CLOUD_URL credentials and TLS.")
    # ensure_index() raises RuntimeError when FT.INFO returns 'unknown command'
    cache.ensure_index()
    raw_indices: Any = cache.client.execute_command("FT._LIST")
    indices = [
        x.decode("utf-8", errors="replace") if isinstance(x, bytes) else str(x)
        for x in (raw_indices or [])
    ]
    return {"ping": True, "redisearch_enabled": True, "indices": indices}


def main(argv: Sequence[str] | None = None) -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(
        description="Seed 300–500 curated VN30 pages into Qdrant Cloud (1 GB) & init Redis Cloud."
    )
    parser.add_argument(
        "--qdrant-url",
        type=str,
        default=os.environ.get("QDRANT_CLOUD_URL", ""),
        help="Qdrant Cloud HTTPS endpoint (defaults to QDRANT_CLOUD_URL env var).",
    )
    parser.add_argument(
        "--qdrant-api-key",
        type=str,
        default=os.environ.get("QDRANT_CLOUD_API_KEY", ""),
        help="Qdrant Cloud API key (defaults to QDRANT_CLOUD_API_KEY env var).",
    )
    parser.add_argument(
        "--redis-url",
        type=str,
        default=os.environ.get("REDIS_CLOUD_URL", ""),
        help="Redis Cloud URL with RediSearch enabled (defaults to REDIS_CLOUD_URL env var).",
    )
    parser.add_argument("--collection", type=str, default=QDRANT_OCR_COLLECTION)
    parser.add_argument("--records-path", type=Path, default=DEFAULT_CORPUS_A_RECORDS)
    parser.add_argument("--ocr-cache-path", type=Path, default=DEFAULT_CORPUS_A_OCR_CACHE)
    parser.add_argument("--limit", type=int, default=DEFAULT_DEMO_PAGES)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--recreate", action="store_true")
    parser.add_argument("--skip-redis", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    pages = select_curated_vn30_pages(
        records_path=args.records_path,
        ocr_cache_path=args.ocr_cache_path,
        limit=args.limit,
    )
    chunks = build_demo_chunks(pages)

    ticker_pages: dict[str, int] = defaultdict(int)
    for p in pages:
        ticker_pages[p.ticker] += 1
    table_chunks = sum(1 for _, _, pl in chunks if pl.has_table)
    # 1024-dim FP32 on disk (~4 KB/chunk) + INT8 in RAM (~1 KB/chunk) + payload (~2 KB/chunk)
    est_storage_mb = round((len(chunks) * 7.0) / 1024.0, 2)
    est_ram_mb = round((len(chunks) * 1.5) / 1024.0, 2)

    if args.dry_run:
        summary = {
            "mode": "dry_run",
            "selected_pages": len(pages),
            "max_allowed_pages": MAX_DEMO_PAGES,
            "generated_chunks": len(chunks),
            "table_chunks": table_chunks,
            "unique_tickers": len(ticker_pages),
            "ticker_page_counts": dict(sorted(ticker_pages.items())),
            "estimated_qdrant_disk_mb": est_storage_mb,
            "estimated_qdrant_int8_ram_mb": est_ram_mb,
        }
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return

    if not args.qdrant_url.strip():
        raise RuntimeError(
            "QDRANT_CLOUD_URL / --qdrant-url is empty. Refusing to seed without target URL."
        )

    t0 = time.perf_counter()
    qdrant = QdrantManager(url=args.qdrant_url.strip(), api_key=args.qdrant_api_key.strip())
    if args.recreate and qdrant.client.collection_exists(args.collection):
        qdrant.delete_collection(args.collection)
    if not qdrant.client.collection_exists(args.collection):
        qdrant.ensure_ocr_collection(
            collection_name=args.collection, quantization="scalar", recreate=True
        )
    flags = enforce_scalar_int8_on_disk(qdrant, args.collection)

    print(
        f"[Demo Seed] Encoding {len(chunks)} chunks ({len(pages)} VN30 pages) "
        "with BGE-M3 ONNX INT8...",
        flush=True,
    )
    encoder = BgeM3OnnxEncoder(intra_op_threads=6)
    texts = [txt for _, txt, _ in chunks]
    vecs = encoder.encode(texts, batch_size=args.batch_size)
    upsert_items = [
        (key, vec.tolist(), payload)
        for (key, _, payload), vec in zip(chunks, vecs, strict=True)
    ]
    upserted = qdrant.upsert_ocr_chunks(
        upsert_items, collection_name=args.collection, batch_size=128
    )
    qdrant.wait_for_collection_green(args.collection, timeout_s=300.0)
    vn30_counts = verify_vn30_presence(qdrant, args.collection)

    redis_status: dict[str, Any] = {"skipped": True}
    if not args.skip_redis:
        redis_status = verify_redis_cloud_redisearch(args.redis_url)

    result = {
        "mode": "cloud_live",
        "collection": args.collection,
        "storage_flags": flags,
        "selected_pages": len(pages),
        "chunks_upserted": upserted,
        "final_point_count": qdrant.count_points(args.collection),
        "vn30_chunk_counts": vn30_counts,
        "redis_cloud": redis_status,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
