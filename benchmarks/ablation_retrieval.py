"""Table 3 Benchmark CLI: Pipeline A (Docling+BGE-M3) vs Pipeline B (ColQwen2/ColPali)."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

from dotenv import load_dotenv

from src.contracts.api_cache import compute_file_sha256
from src.contracts.constants import QDRANT_OCR_COLLECTION, QDRANT_VISION_COLLECTION
from src.contracts.provenance import (
    BenchmarkReport,
    build_provenance,
    resolve_mlflow_tracking_uri,
)
from src.ingestion.ocr_pipeline import build_dense_encoder, run_ocr_pipeline
from src.ingestion.vision_pipeline import (
    DEFAULT_VISION_MODEL,
    ColPaliVisionEncoder,
    run_vision_pipeline,
)
from src.vectorstore.qdrant_manager import QdrantManager, RetrievalHit, measure_container_ram_mb


def deduplicate_hits_to_pages(hits: Sequence[RetrievalHit], top_k: int) -> list[str]:
    """Reduce chunk-level hits into unique ordered page `record_id`s by max score."""
    seen: set[str] = set()
    ordered_pages: list[str] = []
    for h in sorted(hits, key=lambda x: x.score, reverse=True):
        page_key = str(
            h.payload.get("record_id")
            or f"{h.payload.get('doc_id', '')}::p{h.payload.get('page_num', 1)}"
        )
        if page_key in seen:
            continue
        seen.add(page_key)
        ordered_pages.append(page_key)
        if len(ordered_pages) >= top_k:
            break
    return ordered_pages


def compute_recall_at_k(ranked_ids: Sequence[str], relevant_ids: set[str], k: int) -> float:
    """Binary hit@k (1.0 if at least one relevant page appears in top-k)."""
    if not relevant_ids:
        return 0.0
    return 1.0 if any(rid in relevant_ids for rid in ranked_ids[:k]) else 0.0


def compute_mrr_at_k(ranked_ids: Sequence[str], relevant_ids: set[str], k: int) -> float:
    """Reciprocal rank of the first relevant page inside top-k."""
    for rank, rid in enumerate(ranked_ids[:k], start=1):
        if rid in relevant_ids:
            return 1.0 / float(rank)
    return 0.0


def _read_encoder_peak_vram_gib(encoder: Any) -> float:
    """Read optional `peak_vram_gib()` from GPU-capable dense encoders."""
    if hasattr(encoder, "peak_vram_gib"):
        return float(encoder.peak_vram_gib())
    return 0.0


def detect_runtime_gpu_label(requested: str) -> str:
    """Resolve `auto` GPU provenance label via CUDA device properties when available."""
    if requested.strip().lower() != "auto":
        return requested
    try:
        import torch  # type: ignore[import-not-found]

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            vram_gb = max(1, round(props.total_memory / float(1024**3)))
            name_clean = "-".join(str(props.name).split())
            return f"{name_clean}-{vram_gb}GB"
    except ImportError:
        pass
    return "CPU-Docling"


def _percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    sorted_vals = sorted(values)
    idx = min(len(sorted_vals) - 1, max(0, int(round((pct / 100.0) * (len(sorted_vals) - 1)))))
    return float(sorted_vals[idx])


def _select_records_and_queries(
    *,
    corpus_a_path: Path,
    queries_path: Path,
    mode: Literal["smoke", "full"],
    limit: int | None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str]:
    all_records = [
        json.loads(line)
        for line in corpus_a_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    q_obj = json.loads(queries_path.read_text(encoding="utf-8"))
    queries: list[dict[str, Any]] = list(q_obj.get("queries", []))
    dvc_hash = compute_file_sha256(corpus_a_path)

    if mode == "full" and limit is None:
        return all_records, queries, dvc_hash

    target_limit = limit if limit is not None else (20 if mode == "smoke" else len(all_records))
    target_map = {str(q["target_record_id"]): q for q in queries}
    simple_targets = [
        r
        for r in all_records
        if str(r["record_id"]) in target_map and r.get("table_complexity") == "simple"
    ]
    nested_targets = [
        r
        for r in all_records
        if str(r["record_id"]) in target_map and r.get("table_complexity") == "nested_or_scanned"
    ]
    half = max(1, target_limit // 2)
    selected: list[dict[str, Any]] = []
    selected.extend(simple_targets[:half])
    selected.extend(nested_targets[: target_limit - len(selected)])
    selected_ids = {str(r["record_id"]) for r in selected}

    # Fill any remainder deterministically if needed
    for r in all_records:
        if len(selected) >= target_limit:
            break
        if str(r["record_id"]) not in selected_ids:
            selected.append(r)
            selected_ids.add(str(r["record_id"]))

    active_queries = [
        q
        for q in queries
        if set(q.get("relevant_record_ids", [])) & selected_ids
    ]
    return selected, active_queries, dvc_hash


def _evaluate_queries(
    *,
    queries: Sequence[dict[str, Any]],
    search_fn: Any,
) -> dict[str, Any]:
    simple_r5: list[float] = []
    nested_r5: list[float] = []
    all_r5: list[float] = []
    all_r10: list[float] = []
    all_mrr10: list[float] = []
    latencies_ms: list[float] = []

    for q in queries:
        rel = set(str(r) for r in q["relevant_record_ids"])
        t0 = time.perf_counter()
        ranked_pages = search_fn(q)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(elapsed_ms)

        r5 = compute_recall_at_k(ranked_pages, rel, 5)
        r10 = compute_recall_at_k(ranked_pages, rel, 10)
        mrr = compute_mrr_at_k(ranked_pages, rel, 10)

        all_r5.append(r5)
        all_r10.append(r10)
        all_mrr10.append(mrr)
        if q.get("difficulty") == "simple":
            simple_r5.append(r5)
        else:
            nested_r5.append(r5)

    return {
        "queries_evaluated": len(queries),
        "simple_queries": len(simple_r5),
        "nested_queries": len(nested_r5),
        "recall_at_5_simple": round(statistics.mean(simple_r5), 4) if simple_r5 else None,
        "recall_at_5_nested": round(statistics.mean(nested_r5), 4) if nested_r5 else None,
        "recall_at_5_overall": round(statistics.mean(all_r5), 4) if all_r5 else 0.0,
        "recall_at_10_overall": round(statistics.mean(all_r10), 4) if all_r10 else 0.0,
        "mrr_at_10": round(statistics.mean(all_mrr10), 4) if all_mrr10 else 0.0,
        "avg_query_latency_ms": round(statistics.mean(latencies_ms), 2) if latencies_ms else 0.0,
        "p95_query_latency_ms": round(_percentile(latencies_ms, 95.0), 2),
    }


def _format_markdown(
    *,
    mode: str,
    provenance: dict[str, Any],
    pipelines: dict[str, dict[str, Any]],
) -> str:
    lines = [
        f"# Multimodal Retrieval Ablation — Table 3 (`--mode {mode}`)",
        "",
        f"- **Git Commit:** `{provenance['git_commit']}` (dirty={provenance['git_dirty']})",
        f"- **Corpus A SHA:** `{provenance['dvc_data_hash'][:16]}` | "
        f"**Runtime:** `{provenance['gpu_type']}` | **Pages:** `{provenance['sample_size']}`",
        f"- **Timestamp UTC:** `{provenance['timestamp_utc']}`",
        "",
        "| Pipeline | Recall@5 (Simple) | Recall@5 (Nested/Scan) | Recall@10 | MRR@10 | "
        "Avg Query Latency (ms) | Index Container RAM (MB) | Peak GPU VRAM (GiB) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for name in ("ocr", "vision"):
        if name not in pipelines:
            continue
        p = pipelines[name]
        ev = p["eval_metrics"]
        r5_s = (
            f"{ev['recall_at_5_simple']:.4f}" if ev["recall_at_5_simple"] is not None else "N/A"
        )
        r5_n = (
            f"{ev['recall_at_5_nested']:.4f}" if ev["recall_at_5_nested"] is not None else "N/A"
        )
        ram_str = f"{p['index_ram_mb']:.1f}" if p.get("index_ram_mb") is not None else "N/A"
        label = (
            "Pipeline A: `Docling` (Table-Aware) + `BGE-M3`"
            if name == "ocr"
            else f"Pipeline B: `{p.get('vision_model', DEFAULT_VISION_MODEL)}` + `MaxSim` (Binary)"
        )
        lines.append(
            f"| {label} | {r5_s} | {r5_n} | {ev['recall_at_10_overall']:.4f} | "
            f"{ev['mrr_at_10']:.4f} | {ev['avg_query_latency_ms']:.2f} | "
            f"{ram_str} | {p.get('peak_gpu_vram_gib', 0.0):.2f} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    load_dotenv(repo_root / ".env", override=False)

    parser = argparse.ArgumentParser(description="Table 3 Multimodal Retrieval Ablation CLI.")
    parser.add_argument("--mode", choices=["smoke", "full"], default="smoke")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--pipeline", choices=["ocr", "vision", "both"], default="ocr")
    parser.add_argument("--qdrant-url", type=str, default=None)
    parser.add_argument(
        "--corpus-a", type=Path, default=Path("data/interim/corpus_a_records.jsonl")
    )
    parser.add_argument(
        "--queries-file",
        type=Path,
        default=Path("data/processed/splits/retrieval_eval_queries.json"),
    )
    parser.add_argument(
        "--encoder", choices=["auto", "onnx_int8", "torch_fp16"], default="auto"
    )
    parser.add_argument("--ocr-engine", choices=["auto", "docling", "paddle"], default="auto")
    parser.add_argument("--vision-model", type=str, default=DEFAULT_VISION_MODEL)
    parser.add_argument("--vision-batch-size", type=int, default=None)
    parser.add_argument("--reuse-vision-index", action="store_true")
    parser.add_argument("--ocr-collection", type=str, default=QDRANT_OCR_COLLECTION)
    parser.add_argument("--vision-collection", type=str, default=QDRANT_VISION_COLLECTION)
    parser.add_argument("--sync-dir", type=Path, default=None)
    parser.add_argument("--sync-every", type=int, default=50)
    parser.add_argument("--export-snapshot-dir", type=Path, default=None)
    parser.add_argument("--container-name", type=str, default="findoc-qdrant")
    parser.add_argument("--gpu-type", type=str, default="auto")
    parser.add_argument("--no-merge", action="store_true")
    parser.add_argument("--mlflow", action="store_true")
    args = parser.parse_args()

    records, queries, dvc_hash = _select_records_and_queries(
        corpus_a_path=args.corpus_a,
        queries_path=args.queries_file,
        mode=args.mode,
        limit=args.limit,
    )
    if not queries:
        raise RuntimeError(
            "Zero evaluation queries overlap selected Corpus A records. "
            "Run `python -m src.data.build_retrieval_queries` first."
        )

    qdrant = QdrantManager(url=args.qdrant_url)
    out_dir = repo_root / "reports" / ("smoke" if args.mode == "smoke" else "full")
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "phase2_ablation.json"
    md_path = out_dir / "phase2_ablation.md"

    resolved_gpu = detect_runtime_gpu_label(args.gpu_type)
    pipelines_out: dict[str, dict[str, Any]] = {}
    if not args.no_merge and json_path.exists():
        try:
            prev = json.loads(json_path.read_text(encoding="utf-8"))
            pipelines_out = dict(prev.get("metrics", {}).get("pipelines", {}))
        except Exception:  # noqa: BLE001
            pipelines_out = {}

    if args.pipeline in ("ocr", "both"):
        encoder = build_dense_encoder(args.encoder)
        index_stats = run_ocr_pipeline(
            records,
            qdrant=qdrant,
            encoder=encoder,
            collection_name=args.ocr_collection,
            quantization="scalar",
            recreate_collection=True,
            sync_dir=args.sync_dir,
            sync_every=args.sync_every,
            ocr_engine=args.ocr_engine,
            export_snapshot_dir=args.export_snapshot_dir,
        )
        qdrant.wait_for_collection_green(args.ocr_collection)
        q_texts = [str(q["query_text"]) for q in queries]
        q_vecs = encoder.encode(q_texts, batch_size=16)
        q_map = {str(q["query_id"]): q_vecs[i].tolist() for i, q in enumerate(queries)}

        def _search_ocr(q: dict[str, Any]) -> list[str]:
            hits = qdrant.search_ocr(
                q_map[str(q["query_id"])],
                collection_name=args.ocr_collection,
                top_k=40,
                quantization="scalar",
            )
            return deduplicate_hits_to_pages(hits, top_k=10)

        eval_res = _evaluate_queries(queries=queries, search_fn=_search_ocr)
        pipelines_out["ocr"] = {
            "runtime_gpu": resolved_gpu,
            "index_stats": index_stats,
            "eval_metrics": eval_res,
            "index_ram_mb": measure_container_ram_mb(args.container_name),
            "peak_gpu_vram_gib": _read_encoder_peak_vram_gib(encoder),
        }

    if args.pipeline in ("vision", "both"):
        v_encoder = ColPaliVisionEncoder(model_name=args.vision_model)
        index_stats = run_vision_pipeline(
            records,
            qdrant=qdrant,
            encoder=v_encoder,
            collection_name=args.vision_collection,
            quantization="binary",
            recreate_collection=True,
            batch_size=args.vision_batch_size,
            reuse_existing=args.reuse_vision_index,
            export_snapshot_dir=args.export_snapshot_dir,
        )
        qdrant.wait_for_collection_green(args.vision_collection)
        q_texts = [str(q["query_text"]) for q in queries]
        q_mvecs = v_encoder.encode_queries(q_texts, batch_size=8)
        q_vmap = {str(q["query_id"]): q_mvecs[i] for i, q in enumerate(queries)}

        def _search_vision(q: dict[str, Any]) -> list[str]:
            hits = qdrant.search_vision(
                q_vmap[str(q["query_id"])],
                collection_name=args.vision_collection,
                top_k=10,
                oversampling=3.0,
                rescore=True,
            )
            return deduplicate_hits_to_pages(hits, top_k=10)

        eval_res = _evaluate_queries(queries=queries, search_fn=_search_vision)
        pipelines_out["vision"] = {
            "vision_model": args.vision_model,
            "runtime_gpu": resolved_gpu,
            "index_stats": index_stats,
            "eval_metrics": eval_res,
            "index_ram_mb": measure_container_ram_mb(args.container_name),
            "peak_gpu_vram_gib": v_encoder.peak_vram_gib(),
        }

    prov = build_provenance(
        mode=args.mode,
        gpu_type=resolved_gpu,
        sample_size=len(records),
        dvc_data_hash=dvc_hash,
        repo_root=repo_root,
    )
    report = BenchmarkReport(
        provenance=prov,
        metrics={"pipelines": pipelines_out},
    )
    json_path.write_text(
        json.dumps(report.model_dump(mode="json"), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    md_text = _format_markdown(
        mode=args.mode,
        provenance=prov.model_dump(mode="json"),
        pipelines=pipelines_out,
    )
    md_path.write_text(md_text, encoding="utf-8")
    print(md_text)
    print(f"Saved Table 3 reports: {json_path} and {md_path}")

    if args.mlflow:
        import mlflow

        tracking_uri, used_local = resolve_mlflow_tracking_uri(repo_root)
        if used_local:
            print(f"[MLflow] Falling back to local store: {tracking_uri}")
        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment("findoc-vlm-phase2-ablation")
        with mlflow.start_run(run_name=f"ablation_{args.mode}_{args.pipeline}"):
            mlflow.log_params({"mode": args.mode, "pipeline": args.pipeline, "pages": len(records)})
            for pname, pdata in pipelines_out.items():
                for k, v in pdata["eval_metrics"].items():
                    if isinstance(v, (int, float)):
                        mlflow.log_metric(f"{pname}_{k}", float(v))
            mlflow.log_artifact(str(json_path))
            mlflow.log_artifact(str(md_path))


if __name__ == "__main__":
    main()
