"""Colab Pro T4 (16 GB, float16) 100K Corpus B batch embedder (`BAAI/bge-m3`)."""

from __future__ import annotations

import argparse
import gzip
import json
import os
import shutil
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np

from src.contracts.constants import BGE_M3_EMBEDDING_DIM
from src.ingestion.ocr_pipeline import build_dense_encoder


def iter_corpus_b_jsonl(path: Path, *, limit: int | None = None) -> Iterator[dict[str, object]]:
    """Stream Corpus B JSONL or `.jsonl.gz` records lazily in constant O(1) RAM."""
    opener = gzip.open if path.suffix == ".gz" else Path.open
    count = 0
    with opener(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            yield json.loads(line)
            count += 1
            if limit is not None and count >= limit:
                break


def count_corpus_b_records(path: Path, *, limit: int | None = None) -> int:
    total = 0
    for _ in iter_corpus_b_jsonl(path, limit=limit):
        total += 1
    return total


def embed_corpus_b_to_npy(
    *,
    chunks_path: Path,
    output_npy: Path,
    meta_path: Path,
    mode: str = "full",
    limit: int | None = None,
    batch_size: int = 64,
    encoder_mode: str = "torch_fp16",
    sync_dir: Path | None = None,
) -> dict[str, object]:
    """Encode Corpus B chunks into a compact L2-normalized float16 `.npy` memmap array."""
    total = count_corpus_b_records(chunks_path, limit=limit)
    if total == 0:
        raise ValueError(f"Corpus B file contains 0 records: {chunks_path}")

    encoder = build_dense_encoder(encoder_mode)  # type: ignore[arg-type]
    output_npy.parent.mkdir(parents=True, exist_ok=True)
    meta_path.parent.mkdir(parents=True, exist_ok=True)

    tmp_npy = output_npy.with_suffix(".npy.tmp")
    mmap = np.lib.format.open_memmap(
        tmp_npy, mode="w+", dtype=np.float16, shape=(total, BGE_M3_EMBEDDING_DIM)
    )

    t0 = time.perf_counter()
    # Buffer larger super-batches so SentenceTransformer length-sorts internally per GPU micro-batch
    super_batch = max(batch_size * 32, batch_size)
    batch_texts: list[str] = []
    write_idx = 0

    def _flush_batch(target: Any) -> None:
        nonlocal write_idx
        if not batch_texts:
            return
        vecs = np.asarray(encoder.encode(batch_texts, batch_size=batch_size), dtype=np.float16)
        target[write_idx : write_idx + len(vecs)] = vecs
        write_idx += len(vecs)
        batch_texts.clear()
        print(
            f"[Embed Corpus B] {write_idx}/{total} ({time.perf_counter() - t0:.1f}s)",
            flush=True,
        )

    for row in iter_corpus_b_jsonl(chunks_path, limit=limit):
        batch_texts.append(str(row.get("text_markdown") or ""))
        if len(batch_texts) >= super_batch:
            _flush_batch(mmap)

    _flush_batch(mmap)

    mmap.flush()
    del mmap
    os.replace(tmp_npy, output_npy)
    elapsed_s = time.perf_counter() - t0

    meta = {
        "mode": mode,
        "chunks_path": str(chunks_path),
        "embeddings_path": str(output_npy),
        "num_vectors": write_idx,
        "dim": BGE_M3_EMBEDDING_DIM,
        "dtype": "float16",
        "max_seq_length": int(getattr(encoder, "max_length", 512)),
        "batch_size": batch_size,
        "encoder_mode": encoder_mode,
        "elapsed_s": round(elapsed_s, 2),
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    if sync_dir is not None:
        sync_dir.mkdir(parents=True, exist_ok=True)
        for src in (output_npy, meta_path, chunks_path):
            tmp_dst = sync_dir / f"{src.name}.tmp"
            shutil.copy2(src, tmp_dst)
            os.replace(tmp_dst, sync_dir / src.name)

    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch-embed Corpus B chunks to float16 `.npy`.")
    parser.add_argument("--mode", choices=["smoke", "full"], default="full")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--chunks", type=Path, default=Path("data/processed/corpus_b_chunks.jsonl")
    )
    parser.add_argument(
        "--output-npy", type=Path, default=Path("data/processed/corpus_b_embeddings_fp16.npy")
    )
    parser.add_argument(
        "--meta-path", type=Path, default=Path("data/processed/corpus_b_embed_meta.json")
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument(
        "--encoder",
        choices=["auto", "onnx_int8", "torch_fp16"],
        default="torch_fp16",
    )
    parser.add_argument("--sync-dir", type=Path, default=None)
    args = parser.parse_args()

    meta = embed_corpus_b_to_npy(
        chunks_path=args.chunks,
        output_npy=args.output_npy,
        meta_path=args.meta_path,
        mode=args.mode,
        limit=args.limit,
        batch_size=args.batch_size,
        encoder_mode=args.encoder,
        sync_dir=args.sync_dir,
    )
    print(f"Embedded Corpus B: {meta}")


if __name__ == "__main__":
    main()
