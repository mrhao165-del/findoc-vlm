"""Table 4A Benchmark CLI: Sequential Isolated Qdrant Scale & Quantization Stress Test."""

from __future__ import annotations

import argparse
import json
import random
import statistics
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from dotenv import load_dotenv

from src.contracts.api_cache import compute_file_sha256
from src.contracts.provenance import (
    BenchmarkReport,
    build_provenance,
    resolve_mlflow_tracking_uri,
)
from src.ingestion.embed_corpus_b import iter_corpus_b_jsonl
from src.vectorstore.bge_onnx_encoder import SAMPLE_PARITY_QUERIES, BgeM3OnnxEncoder
from src.vectorstore.qdrant_manager import (
    OcrChunkPayload,
    OcrQuantization,
    QdrantManager,
    measure_container_ram_mb,
    restart_qdrant_container,
)

_BENCH_COLLECTION = "findoc_scale_bench"

_SCALE_QUERY_SUFFIXES: tuple[str, ...] = (
    "Doanh thu thuần và lợi nhuận gộp của {ticker} năm {year}.",
    "Tổng tài sản ngắn hạn và nợ phải trả của {ticker} kỳ {year}.",
    "Lưu chuyển tiền thuần hoạt động kinh doanh của {ticker} năm {year}.",
    "Vốn chủ sở hữu và lợi nhuận chưa phân phối {ticker} {year}.",
    "Chi phí tài chính, chi phí lãi vay và giá vốn hàng bán {ticker} {year}.",
    "Tiền và các khoản tương đương tiền của {ticker} trong năm {year}.",
    "Thuyết minh phải thu ngắn hạn khách hàng và hàng tồn kho {ticker} {year}.",
    "Tổng nợ vay tài chính ngắn hạn và dài hạn của {ticker} {year}.",
)


def compute_topk_overlap_recall(
    ann_ids: Sequence[str], exact_ids: Sequence[str], k: int = 10
) -> float:
    """Compute exact-GT Recall@k: |R_q intersection G_q| / min(k, |G_q|)."""
    gt_set = set(exact_ids[:k])
    if not gt_set:
        return 0.0
    return float(len(set(ann_ids[:k]) & gt_set)) / float(len(gt_set))


def _percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, max(0, int(round((pct / 100.0) * (len(s) - 1)))))
    return float(s[idx])


def _load_or_encode_corpus_b(
    *,
    chunks_path: Path,
    limit: int,
    embeddings_npy: Path | None,
    encoder: BgeM3OnnxEncoder,
) -> tuple[list[dict[str, Any]], np.ndarray]:
    records = list(iter_corpus_b_jsonl(chunks_path, limit=limit))
    if not records:
        raise RuntimeError(f"Zero records read from {chunks_path}")

    if embeddings_npy is not None:
        arr = np.load(embeddings_npy, mmap_mode="r")
        if arr.shape[0] < len(records):
            raise ValueError(
                f"Embeddings count {arr.shape[0]} < chunk count {len(records)}"
            )
        return records, np.asarray(arr[: len(records)], dtype=np.float32)

    texts = [str(r.get("text_markdown") or "") for r in records]
    vecs = encoder.encode(texts, batch_size=32)
    return records, vecs


def _build_deterministic_queries(
    records: Sequence[dict[str, Any]],
    *,
    num_queries: int,
    encoder: BgeM3OnnxEncoder,
    seed: int = 42,
) -> list[tuple[str, list[float]]]:
    rng = random.Random(seed)
    pairs = sorted(
        {
            (str(r.get("ticker") or "VNM"), int(r.get("fiscal_year") or 2024))
            for r in records
        }
    )
    rng.shuffle(pairs)
    q_texts: list[str] = list(SAMPLE_PARITY_QUERIES)
    idx = 0
    while len(q_texts) < num_queries:
        ticker, year = pairs[idx % len(pairs)]
        tmpl = _SCALE_QUERY_SUFFIXES[idx % len(_SCALE_QUERY_SUFFIXES)]
        q_texts.append(tmpl.format(ticker=ticker, year=year))
        idx += 1
    q_texts = q_texts[:num_queries]
    q_vecs = encoder.encode(q_texts, batch_size=32)
    return [(q_texts[i], q_vecs[i].tolist()) for i in range(len(q_texts))]


def _index_collection(
    *,
    qdrant: QdrantManager,
    collection_name: str,
    quantization: OcrQuantization,
    records: Sequence[dict[str, Any]],
    vectors: np.ndarray,
) -> tuple[float, int]:
    t0 = time.perf_counter()
    qdrant.ensure_ocr_collection(
        collection_name=collection_name,
        quantization=quantization,
        recreate=True,
    )
    batch_size = 512
    total = len(records)
    for start in range(0, total, batch_size):
        end = min(total, start + batch_size)
        items: list[tuple[str, list[float], OcrChunkPayload]] = []
        for i in range(start, end):
            rec = records[i]
            payload = OcrChunkPayload(
                doc_id=str(rec["doc_id"]),
                ticker=str(rec.get("ticker") or "UNK"),
                fiscal_year=int(rec.get("fiscal_year") or 0),
                page_num=int(rec.get("page_num") or 1),
                chunk_index=int(rec.get("chunk_index") or 0),
                pipeline_type="ocr",
                has_table=bool(rec.get("has_table", False)),
                statement_type=str(rec.get("statement_type") or "other"),
                text_markdown=str(rec.get("text_markdown") or ""),
            )
            items.append((str(rec["chunk_id"]), vectors[i].tolist(), payload))
        qdrant.upsert_ocr_chunks(items, collection_name=collection_name, batch_size=batch_size)
        if end % 20_480 == 0 or end == total:
            print(f"[Qdrant {quantization}] upserted {end}/{total}", flush=True)
    indexed_cnt = qdrant.wait_for_collection_green(collection_name, timeout_s=600.0)
    return time.perf_counter() - t0, indexed_cnt


def _format_markdown(
    *,
    mode: str,
    provenance: dict[str, Any],
    profiles: Sequence[dict[str, Any]],
    num_queries: int,
) -> str:
    lines = [
        f"# Qdrant Scale & Quantization Stress Benchmark — Table 4A (`--mode {mode}`)",
        "",
        f"- **Git Commit:** `{provenance['git_commit']}` (dirty={provenance['git_dirty']})",
        f"- **Corpus B SHA:** `{provenance['dvc_data_hash'][:16]}` | "
        f"**Vectors:** `{provenance['sample_size']}` | "
        f"**Queries:** `{num_queries}` (`exact=True` GT)",
        f"- **Timestamp UTC:** `{provenance['timestamp_utc']}`",
        "",
        "| Qdrant Config (`m=16, ef_construct=128`, sequential isolated RAM) | "
        "Recall@10 vs Exact | Qdrant RSS RAM (MB) | Search p50 (ms) | "
        "Search p95 (ms) | Build Time (s) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    label_map = {
        "none": "Full FP32 (`on_disk=False`, No Quantization)",
        "scalar": "Scalar INT8 (`on_disk=True`, `always_ram=True`, rescore)",
        "binary": "Binary (`on_disk=True`, `always_ram=True`, oversampling=3.0 + rescore)",
    }
    for row in profiles:
        ram_str = f"{row['qdrant_ram_mb']:.1f}" if row.get("qdrant_ram_mb") is not None else "N/A"
        lines.append(
            f"| {label_map[row['quantization']]} | {row['recall_at_10_vs_exact']:.4f} | "
            f"{ram_str} | {row['latency_p50_ms']:.2f} | {row['latency_p95_ms']:.2f} | "
            f"{row['index_build_seconds']:.2f} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    load_dotenv(repo_root / ".env", override=False)

    parser = argparse.ArgumentParser(description="Table 4A Sequential Isolated Qdrant Scale CLI.")
    parser.add_argument("--mode", choices=["smoke", "full"], default="smoke")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--chunks-path", type=Path, default=Path("data/processed/corpus_b_chunks.jsonl")
    )
    parser.add_argument("--embeddings-npy", type=Path, default=None)
    parser.add_argument("--num-queries", type=int, default=None)
    parser.add_argument("--qdrant-url", type=str, default=None)
    parser.add_argument("--container-name", type=str, default="findoc-qdrant")
    parser.add_argument("--no-restart-container", action="store_true")
    parser.add_argument("--gpu-type", type=str, default="Local-Docker-CPU")
    parser.add_argument("--mlflow", action="store_true")
    args = parser.parse_args()

    limit = args.limit if args.limit is not None else (1000 if args.mode == "smoke" else 100_000)
    num_queries = args.num_queries if args.num_queries is not None else (
        50 if args.mode == "smoke" else 500
    )

    encoder = BgeM3OnnxEncoder()
    records, vectors = _load_or_encode_corpus_b(
        chunks_path=args.chunks_path,
        limit=limit,
        embeddings_npy=args.embeddings_npy,
        encoder=encoder,
    )
    queries = _build_deterministic_queries(records, num_queries=num_queries, encoder=encoder)
    qdrant = QdrantManager(url=args.qdrant_url)
    dvc_hash = compute_file_sha256(args.chunks_path)

    gt_path = repo_root / "cache" / f"qdrant_exact_gt_{args.mode}.json"
    gt_path.parent.mkdir(parents=True, exist_ok=True)
    exact_gt: dict[int, list[str]] = {}
    profiles_out: list[dict[str, Any]] = []

    profile_order: tuple[OcrQuantization, ...] = ("none", "scalar", "binary")
    for step_idx, quant in enumerate(profile_order):
        build_s, indexed_cnt = _index_collection(
            qdrant=qdrant,
            collection_name=_BENCH_COLLECTION,
            quantization=quant,
            records=records,
            vectors=vectors,
        )

        # Persist exact brute-force top-10 ground truth on FP32 run BEFORE any ANN run/restart
        if quant == "none":
            for q_idx, (_, q_vec) in enumerate(queries):
                ex_hits = qdrant.search_ocr(
                    q_vec,
                    collection_name=_BENCH_COLLECTION,
                    top_k=10,
                    exact=True,
                )
                exact_gt[q_idx] = [h.point_id for h in ex_hits]
            gt_path.write_text(json.dumps(exact_gt), encoding="utf-8")

        latencies_ms: list[float] = []
        recalls: list[float] = []
        for q_idx, (_, q_vec) in enumerate(queries):
            t_q0 = time.perf_counter()
            ann_hits = qdrant.search_ocr(
                q_vec,
                collection_name=_BENCH_COLLECTION,
                top_k=10,
                exact=False,
                quantization=quant,
                oversampling=3.0,
                rescore=True,
            )
            latencies_ms.append((time.perf_counter() - t_q0) * 1000.0)
            ann_ids = [h.point_id for h in ann_hits]
            recalls.append(compute_topk_overlap_recall(ann_ids, exact_gt[q_idx], k=10))

        ram_mb = measure_container_ram_mb(args.container_name)
        profiles_out.append(
            {
                "quantization": quant,
                "recall_at_10_vs_exact": round(statistics.mean(recalls), 4),
                "indexed_vectors_count": indexed_cnt,
                "qdrant_ram_mb": round(ram_mb, 2) if ram_mb is not None else None,
                "latency_p50_ms": round(_percentile(latencies_ms, 50.0), 2),
                "latency_p95_ms": round(_percentile(latencies_ms, 95.0), 2),
                "index_build_seconds": round(build_s, 2),
            }
        )
        print(f"[Table 4A {quant}] {profiles_out[-1]}", flush=True)

        qdrant.delete_collection(_BENCH_COLLECTION)
        if not args.no_restart_container and step_idx < len(profile_order) - 1:
            ready_url = qdrant.url.rstrip("/") + "/readyz"
            restart_qdrant_container(args.container_name, ready_url=ready_url)
            qdrant = QdrantManager(url=args.qdrant_url)

    prov = build_provenance(
        mode=args.mode,
        gpu_type=args.gpu_type,
        sample_size=len(records),
        dvc_data_hash=dvc_hash,
        repo_root=repo_root,
    )
    report = BenchmarkReport(
        provenance=prov,
        metrics={
            "num_queries": num_queries,
            "exact_gt_file": str(gt_path),
            "profiles": profiles_out,
        },
    )

    out_dir = repo_root / "reports" / ("smoke" if args.mode == "smoke" else "full")
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "phase2_qdrant_scale.json"
    md_path = out_dir / "phase2_qdrant_scale.md"
    json_path.write_text(json.dumps(report.model_dump(mode="json"), indent=2), encoding="utf-8")
    md_text = _format_markdown(
        mode=args.mode,
        provenance=prov.model_dump(mode="json"),
        profiles=profiles_out,
        num_queries=num_queries,
    )
    md_path.write_text(md_text, encoding="utf-8")
    print(md_text)
    print(f"Saved Table 4A reports: {json_path} and {md_path}")

    if args.mlflow:
        import mlflow

        tracking_uri, used_local = resolve_mlflow_tracking_uri(repo_root)
        if used_local:
            print(f"[MLflow] Falling back to local store: {tracking_uri}")
        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment("findoc-vlm-phase2-qdrant-scale")
        with mlflow.start_run(run_name=f"qdrant_scale_{args.mode}_{len(records)}"):
            mlflow.log_params({"mode": args.mode, "vectors": len(records), "queries": num_queries})
            for row in profiles_out:
                q_tag = row["quantization"]
                mlflow.log_metric(f"{q_tag}_recall10", float(row["recall_at_10_vs_exact"]))
                mlflow.log_metric(f"{q_tag}_p95_ms", float(row["latency_p95_ms"]))
                if row["qdrant_ram_mb"] is not None:
                    mlflow.log_metric(f"{q_tag}_ram_mb", float(row["qdrant_ram_mb"]))
            mlflow.log_artifact(str(json_path))
            mlflow.log_artifact(str(md_path))


if __name__ == "__main__":
    main()
