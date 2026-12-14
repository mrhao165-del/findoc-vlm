"""Pipeline B: ColQwen2 / ColPali 128-dim Multi-Vector Vision Indexer (`findoc_vision_pages`)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal, Protocol

from PIL import Image

from src.contracts.api_cache import compute_file_sha256
from src.contracts.constants import QDRANT_VISION_COLLECTION, VLM_MAX_PIXELS
from src.ingestion.ocr_pipeline import normalize_cross_platform_path
from src.vectorstore.qdrant_manager import QdrantManager, VisionPagePayload, VisionQuantization

DEFAULT_VISION_MODEL = "vidore/colqwen2-v1.0"


def resolve_local_processor_source(model_name: str) -> str:
    """Resolve processor files locally to avoid transformers 4.57 double-`.jinja` bug."""
    if Path(model_name).is_dir():
        return model_name
    from huggingface_hub import snapshot_download

    return str(
        snapshot_download(
            model_name,
            ignore_patterns=["*.safetensors", "*.bin", "*.pt"],
        )
    )


def _strip_zero_pad_vectors(rows: list[list[float]], *, eps: float = 1e-6) -> list[list[float]]:
    """Drop all-zero padding vectors from padded batches while guaranteeing non-empty output."""
    if not rows:
        return rows
    kept = [vec for vec in rows if sum(abs(x) for x in vec) > eps]
    return kept if kept else rows


class VisionEncoder(Protocol):
    """Minimal protocol for multi-vector Vision encoders (`ColPaliVisionEncoder`)."""

    recommended_batch_size: int

    def encode_images(
        self, image_paths: Sequence[Path], *, batch_size: int = 4
    ) -> list[list[list[float]]]: ...

    def encode_queries(
        self, queries: Sequence[str], *, batch_size: int = 8
    ) -> list[list[list[float]]]: ...

    def peak_vram_gib(self) -> float: ...


def select_vision_device_and_dtype(*, min_vram_gb: float = 8.0) -> tuple[str, str]:
    """Fail fast if GPU is unavailable or VRAM < `min_vram_gb` (NEVER mock vectors)."""
    try:
        import torch  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch + colpali-engine are not installed in this environment. "
            "Run Pipeline B on Colab Pro L4 (24 GB) via `notebooks/01_colab_colpali_index.ipynb`."
        ) from exc

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU is required for ColQwen2/ColPali multi-vector indexing. "
            "Refusing slow CPU/mock fallback — run `notebooks/01_colab_colpali_index.ipynb`."
        )

    props = torch.cuda.get_device_properties(0)
    vram_gb = props.total_memory / float(1024**3)
    if vram_gb < min_vram_gb:
        raise RuntimeError(
            f"GPU '{props.name}' has {vram_gb:.2f} GiB VRAM (< {min_vram_gb:.1f} GiB min). "
            "Run Pipeline B on Colab Pro L4 (24 GB) via `notebooks/01_colab_colpali_index.ipynb`."
        )

    # T4 (compute capability < 8.0) must strictly avoid bfloat16
    dtype_name = "float16" if props.major < 8 else "bfloat16"
    return "cuda", dtype_name


class ColPaliVisionEncoder:
    """Lazy wrapper around `colpali-engine` supporting `vidore/colqwen2-v1.0` & `colpali-v1.3`."""

    def __init__(self, *, model_name: str = DEFAULT_VISION_MODEL, min_vram_gb: float = 8.0) -> None:
        self.model_name = model_name
        device, dtype_name = select_vision_device_and_dtype(min_vram_gb=min_vram_gb)
        import torch
        from colpali_engine.models import (  # type: ignore[import-not-found]
            ColPali,
            ColPaliProcessor,
            ColQwen2,
            ColQwen2Processor,
        )

        self._torch = torch
        props = torch.cuda.get_device_properties(0)
        vram_gb = props.total_memory / float(1024**3)
        self.vram_gb = vram_gb
        self.recommended_batch_size = 2 if vram_gb < 20.0 else 4
        self.device = "cuda:0" if device == "cuda" else device
        self.dtype = torch.float16 if dtype_name == "float16" else torch.bfloat16
        low_name = model_name.lower()

        if "colqwen2.5" in low_name:
            from colpali_engine.models import (
                ColQwen2_5,
                ColQwen2_5_Processor,
            )

            model_cls: Any = ColQwen2_5
            proc_cls: Any = ColQwen2_5_Processor
        elif "colqwen" in low_name:
            model_cls = ColQwen2
            proc_cls = ColQwen2Processor
        else:
            model_cls = ColPali
            proc_cls = ColPaliProcessor

        torch.cuda.reset_peak_memory_stats()
        self.model = model_cls.from_pretrained(
            model_name,
            torch_dtype=self.dtype,
            device_map=self.device,
        ).eval()
        proc_source = resolve_local_processor_source(model_name)
        self.processor = proc_cls.from_pretrained(proc_source)

    def _encode_image_batch(self, batch_paths: Sequence[Path]) -> list[list[list[float]]]:
        pil_images: list[Image.Image] = []
        batch_inputs: Any = None
        emb: Any = None
        try:
            for p in batch_paths:
                with Image.open(p) as im:
                    px = im.width * im.height
                    if px > VLM_MAX_PIXELS:
                        raise ValueError(
                            f"Image {p} pixels={px} exceeds VLM_MAX_PIXELS={VLM_MAX_PIXELS}"
                        )
                    pil_images.append(im.convert("RGB"))
            batch_inputs = self.processor.process_images(pil_images).to(self.device)
            with self._torch.no_grad():
                emb = self.model(**batch_inputs)
            emb_cpu = emb.detach().to(dtype=self._torch.float32, device="cpu")
            return [_strip_zero_pad_vectors(item.tolist()) for item in emb_cpu]
        finally:
            del batch_inputs, emb
            for im in pil_images:
                im.close()

    def encode_images(
        self, image_paths: Sequence[Path], *, batch_size: int = 4
    ) -> list[list[list[float]]]:
        """Encode page images into 128-dim L2-normalized patch multi-vectors (OOM-safe)."""
        results: list[list[list[float]]] = []
        for batch_idx, start in enumerate(range(0, len(image_paths), batch_size), start=1):
            batch_paths = image_paths[start : start + batch_size]
            try:
                results.extend(self._encode_image_batch(batch_paths))
            except self._torch.cuda.OutOfMemoryError:
                if len(batch_paths) <= 1:
                    raise
                self._torch.cuda.empty_cache()
                for single_path in batch_paths:
                    results.extend(self._encode_image_batch([single_path]))
            if batch_idx % 25 == 0:
                self._torch.cuda.empty_cache()
        return results

    def encode_queries(
        self, queries: Sequence[str], *, batch_size: int = 8
    ) -> list[list[list[float]]]:
        """Encode natural-language queries into 128-dim ColQwen2/ColPali token multi-vectors."""
        results: list[list[list[float]]] = []
        for start in range(0, len(queries), batch_size):
            batch_q = list(queries[start : start + batch_size])
            batch_inputs: Any = None
            emb: Any = None
            try:
                batch_inputs = self.processor.process_queries(batch_q).to(self.device)
                with self._torch.no_grad():
                    emb = self.model(**batch_inputs)
                emb_cpu = emb.detach().to(dtype=self._torch.float32, device="cpu")
                for item in emb_cpu:
                    results.append(_strip_zero_pad_vectors(item.tolist()))
            finally:
                del batch_inputs, emb
        return results

    def peak_vram_gib(self) -> float:
        return round(float(self._torch.cuda.max_memory_allocated()) / float(1024**3), 3)


def run_vision_pipeline(
    records: Sequence[dict[str, Any]],
    *,
    qdrant: QdrantManager,
    encoder: VisionEncoder,
    collection_name: str = QDRANT_VISION_COLLECTION,
    quantization: VisionQuantization = "binary",
    recreate_collection: bool = False,
    batch_size: int | None = None,
    reuse_existing: bool = False,
    export_snapshot_dir: Path | None = None,
) -> dict[str, Any]:
    """Encode 150 DPI page images with ColQwen2/ColPali and upsert to Qdrant `MaxSim`."""
    if (
        reuse_existing
        and qdrant.client.collection_exists(collection_name)
        and qdrant.count_points(collection_name) == len(records)
    ):
        qdrant.disable_hnsw_for_multivector(collection_name)
        print(
            f"[Pipeline B Vision] Reusing existing {len(records)} indexed pages "
            f"in '{collection_name}' (HNSW m=0).",
            flush=True,
        )
        qdrant.wait_for_collection_green(collection_name, timeout_s=600.0)
        reused_snap: str | None = None
        if export_snapshot_dir is not None:
            snap = qdrant.create_and_download_snapshot(collection_name, export_snapshot_dir)
            reused_snap = str(snap)
        return {
            "pages_indexed": len(records),
            "reused_existing_index": True,
            "peak_vram_gib": encoder.peak_vram_gib(),
            "snapshot_path": reused_snap,
        }

    qdrant.ensure_vision_collection(
        collection_name=collection_name,
        quantization=quantization,
        recreate=recreate_collection,
    )

    eff_batch = (
        batch_size
        if batch_size is not None
        else int(getattr(encoder, "recommended_batch_size", 2))
    )
    total = len(records)
    indexed = 0
    for start in range(0, total, eff_batch):
        batch = records[start : start + eff_batch]
        paths = [normalize_cross_platform_path(r["image_path"]) for r in batch]
        multi_vecs = encoder.encode_images(paths, batch_size=eff_batch)

        items: list[tuple[str, list[list[float]], VisionPagePayload]] = []
        for rec, path, mvec in zip(batch, paths, multi_vecs, strict=True):
            ticker = str(rec.get("company_ticker") or "UNKNOWN").upper()
            fiscal_year = int(rec["fiscal_year"]) if rec.get("fiscal_year") is not None else 0
            page_num = int(rec.get("page_num") or 1)
            doc_id = str(rec.get("doc_id") or rec["record_id"])
            rec_id = str(rec["record_id"])
            sha = str(rec.get("image_sha256") or compute_file_sha256(path))
            raw_comp = str(rec.get("table_complexity") or "unknown")
            complexity: Literal["simple", "nested_or_scanned", "unknown"] = (
                "simple"
                if raw_comp == "simple"
                else "nested_or_scanned"
                if raw_comp == "nested_or_scanned"
                else "unknown"
            )

            payload = VisionPagePayload(
                doc_id=doc_id,
                ticker=ticker,
                fiscal_year=fiscal_year,
                page_num=page_num,
                pipeline_type="vision",
                image_uri=path.as_posix(),
                image_sha256=sha,
                table_complexity=complexity,
                record_id=rec_id,
            )
            items.append((f"{rec_id}::vision", mvec, payload))

        qdrant.upsert_vision_pages(items, collection_name=collection_name, batch_size=eff_batch)
        prev_indexed = indexed
        indexed += len(items)
        if (indexed // 50) > (prev_indexed // 50) or indexed == total:
            print(
                f"[Pipeline B Vision] {indexed}/{total} pages indexed | "
                f"batch={eff_batch} peak_vram={encoder.peak_vram_gib():.2f} GiB",
                flush=True,
            )

    snapshot_path: str | None = None
    if export_snapshot_dir is not None:
        qdrant.wait_for_collection_green(collection_name, timeout_s=600.0)
        snap = qdrant.create_and_download_snapshot(collection_name, export_snapshot_dir)
        snapshot_path = str(snap)

    return {
        "pages_indexed": indexed,
        "peak_vram_gib": encoder.peak_vram_gib(),
        "snapshot_path": snapshot_path,
    }
