"""Pipeline A: Docling/PaddleOCR -> table_chunker -> BGE-M3 -> Qdrant (`findoc_ocr_chunks`)."""

from __future__ import annotations

import json
import logging
import os
import shutil
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal, Protocol

from src.contracts.api_cache import compute_file_sha256
from src.contracts.constants import QDRANT_OCR_COLLECTION
from src.ingestion.table_chunker import chunk_markdown_table_aware
from src.vectorstore.qdrant_manager import OcrChunkPayload, OcrQuantization, QdrantManager

OcrEngineMode = Literal["auto", "docling", "paddle"]
DenseEncoderMode = Literal["auto", "onnx_int8", "torch_fp16"]


class DenseTextEncoder(Protocol):
    """Minimal protocol shared between `BgeM3OnnxEncoder` and PyTorch `BGE-M3`."""

    def encode(self, texts: Sequence[str], *, batch_size: int = 16) -> Any: ...


class TorchBgeM3Encoder:
    """Lazy PyTorch GPU/CPU `BAAI/bge-m3` encoder for Colab T4/L4 (`float16`/`bfloat16`)."""

    def __init__(self, model_name: str = "BAAI/bge-m3", *, max_length: int = 512) -> None:
        import torch  # type: ignore[import-not-found]
        import transformers  # type: ignore[import-not-found]
        from sentence_transformers import SentenceTransformer  # type: ignore[import-not-found]

        self.max_length = max_length
        if torch.cuda.is_available():
            major, _ = torch.cuda.get_device_capability(0)
            dtype = torch.float16 if major < 8 else torch.bfloat16
            device = "cuda"
        else:
            dtype = torch.float32
            device = "cpu"
        self._torch = torch
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        self.device = device
        self.dtype_name = str(dtype)

        ver_parts = tuple(
            int(p) for p in str(transformers.__version__).split(".")[:2] if p.isdigit()
        )
        dtype_key = "dtype" if ver_parts >= (4, 56) else "torch_dtype"
        self.model = SentenceTransformer(
            model_name,
            device=device,
            model_kwargs={dtype_key: dtype},
        )
        # Match BgeM3OnnxEncoder 512-token cap so long Markdown tables never OOM Colab T4/L4
        self.model.max_seq_length = max_length

    def peak_vram_gib(self) -> float:
        """Return peak CUDA VRAM allocated (GiB) by this encoder, or 0.0 on CPU."""
        if self.device != "cuda":
            return 0.0
        return round(float(self._torch.cuda.max_memory_allocated()) / float(1024**3), 3)

    def encode(self, texts: Sequence[str], *, batch_size: int = 64) -> Any:
        return self.model.encode(
            list(texts),
            batch_size=batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )


def build_dense_encoder(mode: DenseEncoderMode = "auto") -> DenseTextEncoder:
    """Select `BgeM3OnnxEncoder` (CPU/Gateway parity) or PyTorch FP16 (CUDA batch)."""
    if mode == "onnx_int8":
        from src.vectorstore.bge_onnx_encoder import BgeM3OnnxEncoder

        return BgeM3OnnxEncoder()
    if mode == "torch_fp16":
        return TorchBgeM3Encoder()

    try:
        import torch

        if torch.cuda.is_available():
            return TorchBgeM3Encoder()
    except ImportError:
        pass
    from src.vectorstore.bge_onnx_encoder import BgeM3OnnxEncoder

    return BgeM3OnnxEncoder()


def normalize_cross_platform_path(raw_path: str | Path) -> Path:
    """Resolve manifests containing Windows backslashes cleanly on Linux Colab."""
    return Path(str(raw_path).replace("\\", "/"))


class DoclingOcrExtractor:
    """Real OCR extractor using `Docling` (with optional `PaddleOCR` scan fallback)."""

    def __init__(self, *, engine: OcrEngineMode = "auto") -> None:
        self.engine = engine
        self._docling_converter: Any = None
        self._paddle_ocr: Any = None

        if engine in ("auto", "docling"):
            self._init_docling()
        elif engine == "paddle":
            self._init_paddle()

    def _init_docling(self) -> None:
        try:
            from docling.datamodel.base_models import InputFormat  # type: ignore[import-not-found]
            from docling.datamodel.pipeline_options import (  # type: ignore[import-not-found]
                PdfPipelineOptions,
                RapidOcrOptions,
            )
            from docling.document_converter import (  # type: ignore[import-not-found]
                DocumentConverter,
                ImageFormatOption,
                PdfFormatOption,
            )
        except ImportError as exc:
            raise RuntimeError(
                "Docling is not installed in the current environment. "
                "Run Pipeline A using `.venv-docling` (local) or `/content/venv-docling` (Colab)."
            ) from exc

        pipe_opts = PdfPipelineOptions(
            do_ocr=True,
            do_table_structure=True,
            ocr_options=RapidOcrOptions(rapidocr_params={"Global.log_level": "error"}),
        )
        logging.getLogger("RapidOCR").setLevel(logging.ERROR)
        logging.getLogger("rapidocr").setLevel(logging.ERROR)
        logging.getLogger("docling.models.stages.ocr.rapid_ocr_model").setLevel(logging.ERROR)
        self._docling_converter = DocumentConverter(
            format_options={
                InputFormat.PDF: PdfFormatOption(pipeline_options=pipe_opts),
                InputFormat.IMAGE: ImageFormatOption(pipeline_options=pipe_opts),
            }
        )

    def _init_paddle(self) -> None:
        try:
            from paddleocr import PaddleOCR  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "PaddleOCR requested but not installed. Install optional `[paddle]` extra."
            ) from exc
        self._paddle_ocr = PaddleOCR(use_angle_cls=True, lang="vi", show_log=False)

    def _run_paddle(self, image_path: Path) -> str:
        if self._paddle_ocr is None:
            self._init_paddle()
        result = self._paddle_ocr.ocr(str(image_path), cls=True)
        lines: list[str] = []
        for page in result or []:
            for entry in page or []:
                if entry and len(entry) >= 2 and entry[1]:
                    txt = str(entry[1][0]).strip()
                    if txt:
                        lines.append(txt)
        return "\n".join(lines).strip()

    def extract_markdown(self, image_path: Path) -> tuple[str, str]:
        """Run real OCR/layout extraction on `image_path`; returns `(markdown, engine_used)`."""
        if not image_path.exists():
            raise FileNotFoundError(f"OCR input image missing: {image_path}")

        if self.engine == "paddle":
            return self._run_paddle(image_path), "paddle"

        conv_res = self._docling_converter.convert(str(image_path))
        markdown = str(conv_res.document.export_to_markdown() or "").strip()

        alnum_chars = sum(1 for ch in markdown if ch.isalnum())
        if alnum_chars < 20 and self.engine == "auto":
            try:
                paddle_md = self._run_paddle(image_path)
                if sum(1 for ch in paddle_md if ch.isalnum()) > alnum_chars:
                    return paddle_md, "paddle_fallback"
            except RuntimeError:
                pass
        return markdown, "docling"


def _atomic_sync_file(src: Path, sync_dir: Path) -> None:
    sync_dir.mkdir(parents=True, exist_ok=True)
    dest = sync_dir / src.name
    tmp = sync_dir / f"{src.name}.tmp"
    shutil.copy2(src, tmp)
    os.replace(tmp, dest)


class OcrCacheStore:
    """Idempotent `image_sha256`-keyed OCR cache with periodic atomic Drive sync."""

    def __init__(self, cache_path: Path) -> None:
        self.cache_path = cache_path
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.entries: dict[str, dict[str, Any]] = {}
        self._load_existing()

    def _load_existing(self) -> None:
        if not self.cache_path.exists():
            return
        had_corrupt_line = False
        for line in self.cache_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                had_corrupt_line = True
                continue
            if not isinstance(row, dict):
                had_corrupt_line = True
                continue
            sha = str(row.get("image_sha256") or "")
            if sha:
                self.entries[sha] = row
        if had_corrupt_line:
            tmp_path = self.cache_path.with_suffix(".jsonl.tmp")
            content = "".join(
                json.dumps(v, ensure_ascii=False) + "\n" for v in self.entries.values()
            )
            tmp_path.write_text(content, encoding="utf-8")
            os.replace(tmp_path, self.cache_path)

    def get(self, image_sha256: str) -> dict[str, Any] | None:
        return self.entries.get(image_sha256)

    def put_and_append(self, row: dict[str, Any]) -> None:
        sha = str(row["image_sha256"])
        self.entries[sha] = row
        with self.cache_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fh.flush()


def run_ocr_pipeline(
    records: Sequence[dict[str, Any]],
    *,
    qdrant: QdrantManager,
    encoder: DenseTextEncoder,
    collection_name: str = QDRANT_OCR_COLLECTION,
    quantization: OcrQuantization = "scalar",
    recreate_collection: bool = False,
    ocr_cache_path: Path = Path("data/interim/pipeline_a_ocr_cache.jsonl"),
    ocr_engine: OcrEngineMode = "auto",
    resume: bool = True,
    sync_dir: Path | None = None,
    sync_every: int = 50,
    max_chars: int = 2400,
    export_snapshot_dir: Path | None = None,
) -> dict[str, Any]:
    """Run real OCR (zero GT leakage) -> table-aware chunking -> BGE-M3 -> Qdrant."""
    if resume and sync_dir is not None:
        synced_src = sync_dir / ocr_cache_path.name
        if synced_src.exists() and (
            not ocr_cache_path.exists()
            or synced_src.stat().st_size > ocr_cache_path.stat().st_size
        ):
            ocr_cache_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(synced_src, ocr_cache_path)

    cache = OcrCacheStore(ocr_cache_path) if resume else OcrCacheStore(ocr_cache_path)
    if not resume and ocr_cache_path.exists():
        ocr_cache_path.unlink()
        cache = OcrCacheStore(ocr_cache_path)

    qdrant.ensure_ocr_collection(
        collection_name=collection_name,
        quantization=quantization,
        recreate=recreate_collection,
    )

    extractor: DoclingOcrExtractor | None = None
    ocr_cache_hits = 0
    new_ocr_pages = 0
    total_chunks = 0
    table_chunks = 0
    fallback_count = 0

    chunk_texts: list[str] = []
    chunk_meta: list[tuple[str, OcrChunkPayload]] = []

    def flush_embeddings() -> None:
        nonlocal total_chunks
        if not chunk_texts:
            return
        vecs = encoder.encode(chunk_texts, batch_size=32)
        items = [
            (key, vec.tolist(), payload)
            for (key, payload), vec in zip(chunk_meta, vecs, strict=True)
        ]
        qdrant.upsert_ocr_chunks(items, collection_name=collection_name)
        total_chunks += len(items)
        chunk_texts.clear()
        chunk_meta.clear()

    total_records = len(records)
    for idx, rec in enumerate(records, start=1):
        img_path = normalize_cross_platform_path(rec["image_path"])
        img_sha = str(rec.get("image_sha256") or compute_file_sha256(img_path))

        cached = cache.get(img_sha) if resume else None
        if cached is not None:
            markdown = str(cached["markdown"])
            engine_used = str(cached.get("engine_used", "cached"))
            ocr_cache_hits += 1
        else:
            if extractor is None:
                extractor = DoclingOcrExtractor(engine=ocr_engine)
            markdown, engine_used = extractor.extract_markdown(img_path)
            if engine_used != "docling":
                fallback_count += 1
            cache.put_and_append(
                {
                    "record_id": rec["record_id"],
                    "image_sha256": img_sha,
                    "engine_used": engine_used,
                    "chars": len(markdown),
                    "markdown": markdown,
                }
            )
            new_ocr_pages += 1
            if sync_dir is not None and new_ocr_pages % max(1, sync_every) == 0:
                _atomic_sync_file(cache.cache_path, sync_dir)

        blocks = chunk_markdown_table_aware(markdown, max_chars=max_chars)
        if not blocks:
            fallback_txt = f"{rec.get('company_ticker') or ''} {rec.get('doc_id', '')}".strip()
            blocks = chunk_markdown_table_aware(fallback_txt or "empty_page", max_chars=max_chars)

        ticker = str(rec.get("company_ticker") or "UNKNOWN").upper()
        fiscal_year = int(rec["fiscal_year"]) if rec.get("fiscal_year") is not None else 0
        page_num = int(rec.get("page_num") or 1)
        doc_id = str(rec.get("doc_id") or rec["record_id"])
        rec_id = str(rec["record_id"])
        raw_comp = str(rec.get("table_complexity") or "unknown")
        complexity: Literal["simple", "nested_or_scanned", "unknown"] = (
            "simple"
            if raw_comp == "simple"
            else "nested_or_scanned"
            if raw_comp == "nested_or_scanned"
            else "unknown"
        )

        for c_idx, blk in enumerate(blocks):
            if blk.has_table:
                table_chunks += 1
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
                record_id=rec_id,
                table_complexity=complexity,
            )
            chunk_texts.append(blk.text)
            chunk_meta.append((f"{rec_id}::ocr::c{c_idx}", payload))

        if len(chunk_texts) >= 128:
            flush_embeddings()

        if idx % 25 == 0 or idx == total_records:
            pending_chunks = len(chunk_texts)
            print(
                f"[Pipeline A OCR] {idx}/{total_records} pages | "
                f"ocr_hits={ocr_cache_hits} new={new_ocr_pages} "
                f"chunks={total_chunks + pending_chunks}",
                flush=True,
            )

    flush_embeddings()
    if sync_dir is not None and new_ocr_pages > 0:
        _atomic_sync_file(cache.cache_path, sync_dir)

    snapshot_path: str | None = None
    if export_snapshot_dir is not None:
        qdrant.wait_for_collection_green(collection_name)
        snap = qdrant.create_and_download_snapshot(collection_name, export_snapshot_dir)
        snapshot_path = str(snap)

    return {
        "pages_indexed": total_records,
        "ocr_cache_hits": ocr_cache_hits,
        "new_ocr_pages": new_ocr_pages,
        "paddle_fallbacks": fallback_count,
        "chunks_indexed": total_chunks,
        "table_chunks_indexed": table_chunks,
        "snapshot_path": snapshot_path,
    }
