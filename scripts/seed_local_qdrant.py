"""Seed local Qdrant (`findoc_ocr_chunks`) with Corpus A VN30 + 100K Corpus B & DLQ fixtures.

Guarantees User Constraint (c):
  After restoring Corpus A VN30 and BEFORE upserting 100,000 Corpus B chunks, strictly verifies
  (and applies `update_collection` if needed) that `findoc_ocr_chunks` has:
    - `VectorParams.on_disk == True`
    - `on_disk_payload == True`
    - `ScalarQuantization(type=INT8, always_ram=True)`
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pypdfium2 as pdfium  # type: ignore[import-untyped]
from qdrant_client import models

from src.contracts.constants import QDRANT_OCR_COLLECTION
from src.ingestion.embed_corpus_b import iter_corpus_b_jsonl
from src.ingestion.table_chunker import chunk_markdown_table_aware
from src.vectorstore.bge_onnx_encoder import BgeM3OnnxEncoder
from src.vectorstore.qdrant_manager import OcrChunkPayload, QdrantManager, measure_container_ram_mb

DEFAULT_SNAPSHOT_DIR = Path("data/processed/snapshots")
DEFAULT_CORPUS_A_RECORDS = Path("data/interim/corpus_a_records.jsonl")
DEFAULT_CORPUS_A_OCR_CACHE = Path("data/processed/pipeline_a_ocr_cache.jsonl")
DEFAULT_CORPUS_B_CHUNKS = Path("data/processed/corpus_b_chunks.jsonl.gz")
DEFAULT_CORPUS_B_EMBEDDINGS = Path("data/processed/corpus_b_embeddings_fp16.npy")
DEFAULT_FIXTURES_DIR = Path("data/sample_fixtures")
DEFAULT_HF_PDFS_DIR = Path("data/interim/hf_pdfs/pdf_files")


def _find_latest_ocr_snapshot(snapshot_dir: Path) -> Path | None:
    if not snapshot_dir.exists():
        return None
    matches = sorted(snapshot_dir.glob("findoc_ocr_chunks-*.snapshot*"))
    return matches[-1] if matches else None


def inspect_collection_storage_flags(
    qdrant: QdrantManager, collection_name: str
) -> dict[str, bool]:
    """Read live Qdrant collection flags for `vectors.on_disk`, `on_disk_payload`, and INT8."""
    info = qdrant.client.get_collection(collection_name)
    params = info.config.params
    vectors = params.vectors
    vec_cfg = next(iter(vectors.values()), None) if isinstance(vectors, dict) else vectors

    vectors_on_disk = bool(getattr(vec_cfg, "on_disk", False))
    on_disk_payload = bool(getattr(params, "on_disk_payload", False))
    quant = info.config.quantization_config
    scalar_int8_ram = bool(
        isinstance(quant, models.ScalarQuantization)
        and quant.scalar.type == models.ScalarType.INT8
        and bool(quant.scalar.always_ram)
    )
    return {
        "vectors_on_disk": vectors_on_disk,
        "on_disk_payload": on_disk_payload,
        "scalar_int8_always_ram": scalar_int8_ram,
    }


def enforce_scalar_int8_on_disk(
    qdrant: QdrantManager,
    collection_name: str = QDRANT_OCR_COLLECTION,
) -> dict[str, bool]:
    """Verify & enforce `vectors.on_disk=True`, `on_disk_payload=True`, and Scalar INT8 RAM."""
    flags = inspect_collection_storage_flags(qdrant, collection_name)
    if not all(flags.values()):
        print(
            f"[Qdrant Guard] Collection '{collection_name}' flags need update: {flags}. "
            "Applying Scalar INT8 + on_disk=True + on_disk_payload=True...",
            flush=True,
        )
        qdrant.client.update_collection(
            collection_name=collection_name,
            vectors_config={"": models.VectorParamsDiff(on_disk=True)},
            params=models.CollectionParamsDiff(on_disk_payload=True),
            quantization_config=models.ScalarQuantization(
                scalar=models.ScalarQuantizationConfig(
                    type=models.ScalarType.INT8,
                    quantile=0.99,
                    always_ram=True,
                )
            ),
        )
        qdrant.wait_for_collection_green(collection_name, timeout_s=300.0)
        flags = inspect_collection_storage_flags(qdrant, collection_name)

    if not all(flags.values()):
        raise RuntimeError(
            f"Collection '{collection_name}' failed mandatory 16GB RAM storage guard: {flags}"
        )
    print(f"[Qdrant Guard] Verified '{collection_name}': {flags}", flush=True)
    return flags


def create_dlq_sample_fixtures(
    fixtures_dir: Path = DEFAULT_FIXTURES_DIR,
    hf_pdfs_dir: Path = DEFAULT_HF_PDFS_DIR,
) -> dict[str, str]:
    """Generate 1 crisp real 1-page VN30 PDF + 1 corrupted poison PDF for Phase 4 DLQ gate."""
    fixtures_dir.mkdir(parents=True, exist_ok=True)
    valid_pdf = fixtures_dir / "sample_valid_vn30.pdf"
    poison_pdf = fixtures_dir / "corrupted_poison.pdf"

    if not valid_pdf.exists() or valid_pdf.stat().st_size == 0:
        pdfs = sorted(hf_pdfs_dir.rglob("*.pdf")) if hf_pdfs_dir.exists() else []
        if not pdfs:
            raise FileNotFoundError(
                f"No real VN30 PDFs found under {hf_pdfs_dir} to build sample_valid_vn30.pdf"
            )
        # Pick a medium-small real audited VN30 financial PDF and extract 1 page cleanly
        src_pdf = min(pdfs, key=lambda p: p.stat().st_size)
        src_doc = pdfium.PdfDocument(str(src_pdf))
        out_doc = pdfium.PdfDocument.new()
        try:
            # Page index 4 (5th page) typically contains Balance Sheet / Income Statement
            page_idx = min(4, max(0, len(src_doc) - 1))
            out_doc.import_pages(src_doc, pages=[page_idx])
            out_doc.save(str(valid_pdf))
        finally:
            out_doc.close()
            src_doc.close()

    poison_pdf.write_bytes(
        b"%PDF-1.7\n%%INTENTIONALLY-CORRUPTED-FINDOC-DLQ-FIXTURE\n\x00\xff\xfe\xfdEOF"
    )
    return {
        "valid_pdf": valid_pdf.as_posix(),
        "poison_pdf": poison_pdf.as_posix(),
    }


def upsert_corpus_b_into_collection(
    *,
    qdrant: QdrantManager,
    collection_name: str,
    chunks_path: Path,
    embeddings_npy: Path,
    limit: int = 100_000,
    batch_size: int = 512,
) -> int:
    """Stream precomputed Corpus B FP16 vectors + chunks into `findoc_ocr_chunks`."""
    if not chunks_path.is_file() or not embeddings_npy.is_file():
        raise FileNotFoundError(
            f"Missing Corpus B artifacts: {chunks_path} or {embeddings_npy}."
        )
    vecs_mmap = np.load(embeddings_npy, mmap_mode="r")
    t0 = time.perf_counter()
    batch_items: list[tuple[str, list[float], OcrChunkPayload]] = []
    inserted = 0

    for idx, rec in enumerate(iter_corpus_b_jsonl(chunks_path, limit=limit)):
        if idx >= vecs_mmap.shape[0]:
            break
        payload = OcrChunkPayload(
            doc_id=str(rec["doc_id"]),
            ticker=str(rec.get("ticker") or "UNK").upper(),
            fiscal_year=int(str(rec.get("fiscal_year") or 0)),
            page_num=int(str(rec.get("page_num") or 1)),
            chunk_index=int(str(rec.get("chunk_index") or 0)),
            pipeline_type="ocr",
            has_table=bool(rec.get("has_table", False)),
            statement_type=str(rec.get("statement_type") or "other"),
            text_markdown=str(rec.get("text_markdown") or ""),
        )
        vec_list = np.asarray(vecs_mmap[idx], dtype=np.float32).tolist()
        batch_items.append((f"corpus_b::{rec['chunk_id']}", vec_list, payload))

        if len(batch_items) >= batch_size:
            inserted += qdrant.upsert_ocr_chunks(
                batch_items, collection_name=collection_name, batch_size=batch_size
            )
            batch_items.clear()
            if inserted % 20_480 == 0:
                print(
                    f"[Seed Corpus B] upserted {inserted}/{limit} chunks "
                    f"({time.perf_counter() - t0:.1f}s)",
                    flush=True,
                )

    if batch_items:
        inserted += qdrant.upsert_ocr_chunks(
            batch_items, collection_name=collection_name, batch_size=batch_size
        )
        batch_items.clear()

    qdrant.wait_for_collection_green(collection_name, timeout_s=600.0)
    return inserted


def upsert_corpus_a_from_ocr_cache(
    *,
    qdrant: QdrantManager,
    collection_name: str,
    records_path: Path = DEFAULT_CORPUS_A_RECORDS,
    ocr_cache_path: Path = DEFAULT_CORPUS_A_OCR_CACHE,
    tickers_only: Sequence[str] | None = None,
    max_chars: int = 2400,
    batch_size: int = 32,
) -> int:
    """Index real VN30 Corpus A chunks from cached Docling OCR using BGE-M3 ONNX INT8.

    Solves Qdrant v1.20+ incompatibility with legacy v1.13 RocksDB snapshot segments without
    re-running Docling OCR or loading PyTorch.
    """
    if not records_path.is_file() or not ocr_cache_path.is_file():
        raise FileNotFoundError(
            f"Missing Corpus A cache files: {records_path} or {ocr_cache_path}"
        )

    ocr_by_sha: dict[str, str] = {}
    ocr_by_rid: dict[str, str] = {}
    for line in ocr_cache_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        md = str(row.get("markdown") or "")
        if row.get("image_sha256"):
            ocr_by_sha[str(row["image_sha256"])] = md
        if row.get("record_id"):
            ocr_by_rid[str(row["record_id"])] = md

    ticker_filter = {t.strip().upper() for t in tickers_only} if tickers_only else None
    chunk_texts: list[str] = []
    chunk_meta: list[tuple[str, OcrChunkPayload]] = []

    for line in records_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        raw_tk = rec.get("company_ticker")
        if not raw_tk:
            continue
        ticker = str(raw_tk).strip().upper()
        if ticker_filter is not None and ticker not in ticker_filter:
            continue

        rid = str(rec["record_id"])
        sha = str(rec.get("image_sha256") or "")
        md = ocr_by_sha.get(sha) or ocr_by_rid.get(rid) or ""
        if not md.strip():
            continue

        blocks = chunk_markdown_table_aware(md, max_chars=max_chars)
        fiscal_year = int(str(rec.get("fiscal_year") or 0))
        page_num = int(str(rec.get("page_num") or 1))
        doc_id = str(rec.get("doc_id") or rid)
        for c_idx, blk in enumerate(blocks):
            payload = OcrChunkPayload(
                doc_id=doc_id,
                ticker=ticker,
                fiscal_year=fiscal_year,
                page_num=page_num,
                chunk_index=c_idx,
                pipeline_type="ocr",
                has_table=blk.has_table,
                statement_type=blk.statement_type,
                text_markdown=blk.text,
                record_id=rid,
                table_complexity="unknown",
            )
            chunk_texts.append(blk.text)
            chunk_meta.append((f"{rid}::ocr::c{c_idx}", payload))

    if not chunk_texts:
        return 0

    print(
        f"[Seed Corpus A] Encoding {len(chunk_texts)} cached VN30 chunks with BGE-M3 ONNX INT8...",
        flush=True,
    )
    t0 = time.perf_counter()
    encoder = BgeM3OnnxEncoder(intra_op_threads=6)
    vecs = encoder.encode(chunk_texts, batch_size=batch_size)
    items = [
        (key, vec.tolist(), payload)
        for (key, payload), vec in zip(chunk_meta, vecs, strict=True)
    ]
    upserted = qdrant.upsert_ocr_chunks(items, collection_name=collection_name, batch_size=256)
    qdrant.wait_for_collection_green(collection_name, timeout_s=300.0)
    print(
        f"[Seed Corpus A] Upserted {upserted} VN30 chunks in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )
    return upserted


def verify_vn30_presence(
    qdrant: QdrantManager,
    collection_name: str,
    tickers: tuple[str, ...] = ("VNM", "HPG", "FPT", "VCB", "MBB", "SSI", "GAS", "VND", "ACB"),
) -> dict[str, int]:
    counts: dict[str, int] = {}
    for tk in tickers:
        flt = models.Filter(
            must=[models.FieldCondition(key="ticker", match=models.MatchValue(value=tk))]
        )
        res = qdrant.client.count(collection_name=collection_name, count_filter=flt, exact=True)
        counts[tk] = int(res.count)
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Seed local Qdrant with Corpus A VN30 + 100K Corpus B (Scalar INT8 on_disk)."
    )
    parser.add_argument("--qdrant-url", type=str, default="http://127.0.0.1:6333")
    parser.add_argument("--collection", type=str, default=QDRANT_OCR_COLLECTION)
    parser.add_argument("--snapshot-dir", type=Path, default=DEFAULT_SNAPSHOT_DIR)
    parser.add_argument("--corpus-b-chunks", type=Path, default=DEFAULT_CORPUS_B_CHUNKS)
    parser.add_argument("--corpus-b-npy", type=Path, default=DEFAULT_CORPUS_B_EMBEDDINGS)
    parser.add_argument("--corpus-b-limit", type=int, default=100_000)
    parser.add_argument("--corpus-a-records", type=Path, default=DEFAULT_CORPUS_A_RECORDS)
    parser.add_argument("--corpus-a-ocr-cache", type=Path, default=DEFAULT_CORPUS_A_OCR_CACHE)
    parser.add_argument(
        "--corpus-a-tickers",
        type=str,
        default="",
        help="Optional comma-separated VN30 ticker filter when indexing Corpus A from OCR cache.",
    )
    parser.add_argument("--skip-corpus-a-cache", action="store_true")
    parser.add_argument("--recreate", action="store_true")
    parser.add_argument("--skip-corpus-b", action="store_true")
    parser.add_argument("--create-fixtures", action="store_true")
    args = parser.parse_args()

    qdrant = QdrantManager(url=args.qdrant_url)
    col = args.collection
    snapshot = _find_latest_ocr_snapshot(args.snapshot_dir)

    if args.recreate and qdrant.client.collection_exists(col):
        print(f"[Seed] Deleting existing collection '{col}' (--recreate).", flush=True)
        qdrant.delete_collection(col)

    if not qdrant.client.collection_exists(col):
        if snapshot is not None:
            print(f"[Seed] Restoring Corpus A VN30 snapshot: {snapshot}", flush=True)
            qdrant.restore_snapshot_file(col, snapshot)
            qdrant.wait_for_collection_green(col, timeout_s=300.0)
            qdrant._ensure_ocr_indexes(col)
        else:
            print(
                f"[Seed] No Corpus A snapshot found under {args.snapshot_dir}; "
                "creating empty Scalar INT8 collection.",
                flush=True,
            )
            qdrant.ensure_ocr_collection(collection_name=col, quantization="scalar", recreate=True)

    # Mandatory User Constraint (c): verify/enforce Scalar INT8 + on_disk=True BEFORE 100K upsert
    flags = enforce_scalar_int8_on_disk(qdrant, col)
    count_after_a = qdrant.count_points(col)
    print(f"[Seed] Points before Corpus A cache check: {count_after_a}", flush=True)

    vn30_before = verify_vn30_presence(qdrant, col)
    upserted_a_cache = 0
    missing_flagship = any(vn30_before.get(tk, 0) == 0 for tk in ("VNM", "HPG", "FPT", "VCB"))
    if not args.skip_corpus_a_cache and missing_flagship:
        ticker_list = [t.strip() for t in args.corpus_a_tickers.split(",") if t.strip()] or None
        upserted_a_cache = upsert_corpus_a_from_ocr_cache(
            qdrant=qdrant,
            collection_name=col,
            records_path=args.corpus_a_records,
            ocr_cache_path=args.corpus_a_ocr_cache,
            tickers_only=ticker_list,
        )

    inserted_b = 0
    current_count = qdrant.count_points(col)
    if not args.skip_corpus_b and current_count < args.corpus_b_limit:
        inserted_b = upsert_corpus_b_into_collection(
            qdrant=qdrant,
            collection_name=col,
            chunks_path=args.corpus_b_chunks,
            embeddings_npy=args.corpus_b_npy,
            limit=args.corpus_b_limit,
        )

    final_count = qdrant.count_points(col)
    vn30_counts = verify_vn30_presence(qdrant, col)
    ram_mb = measure_container_ram_mb("findoc-qdrant")

    fixtures: dict[str, str] = {}
    if args.create_fixtures:
        fixtures = create_dlq_sample_fixtures()

    summary: dict[str, Any] = {
        "collection": col,
        "storage_flags": flags,
        "points_before_cache_seed": count_after_a,
        "corpus_a_cache_upserted": upserted_a_cache,
        "corpus_b_upserted": inserted_b,
        "final_point_count": final_count,
        "vn30_chunk_counts": vn30_counts,
        "qdrant_ram_mb": round(ram_mb, 2) if ram_mb is not None else None,
        "fixtures": fixtures,
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
