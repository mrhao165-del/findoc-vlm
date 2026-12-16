"""Qdrant vector store manager using qdrant-client>=1.12 (`query_points` API)."""

from __future__ import annotations

import os
import re
import subprocess
import time
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import httpx
from pydantic import BaseModel, ConfigDict, Field
from qdrant_client import QdrantClient, models

from src.contracts.constants import (
    BGE_M3_EMBEDDING_DIM,
    COLPALI_EMBEDDING_DIM,
    QDRANT_OCR_COLLECTION,
    QDRANT_VISION_COLLECTION,
)

OcrQuantization = Literal["none", "scalar", "binary"]
VisionQuantization = Literal["none", "binary"]

_MEM_USAGE_RE = re.compile(r"([0-9]+(?:\.[0-9]+)?)\s*([KMG]i?B|B)", re.IGNORECASE)
_PROC_VMRSS_RE = re.compile(r"^VmRSS:\s*(\d+)\s*kB\b", re.MULTILINE | re.IGNORECASE)


class OcrChunkPayload(BaseModel):
    """Strict payload schema for `findoc_ocr_chunks` (docs/01-contracts.md#qdrant-schema)."""

    model_config = ConfigDict(extra="forbid")

    doc_id: str = Field(..., min_length=1)
    ticker: str = Field(..., min_length=1)
    fiscal_year: int = Field(..., ge=0)
    page_num: int = Field(..., ge=0)
    chunk_index: int = Field(..., ge=0)
    pipeline_type: Literal["ocr"] = "ocr"
    has_table: bool
    statement_type: str = Field(..., min_length=1)
    text_markdown: str
    record_id: str | None = None
    table_complexity: Literal["simple", "nested_or_scanned", "unknown"] = "unknown"


class VisionPagePayload(BaseModel):
    """Strict payload schema for `findoc_vision_pages` (docs/01-contracts.md#qdrant-schema)."""

    model_config = ConfigDict(extra="forbid")

    doc_id: str = Field(..., min_length=1)
    ticker: str = Field(..., min_length=1)
    fiscal_year: int = Field(..., ge=0)
    page_num: int = Field(..., ge=0)
    pipeline_type: Literal["vision"] = "vision"
    image_uri: str = Field(..., min_length=1)
    image_sha256: str = Field(..., min_length=1)
    table_complexity: Literal["simple", "nested_or_scanned", "unknown"] = "unknown"
    record_id: str | None = None


class RetrievalHit(BaseModel):
    """Unified scored retrieval hit across Pipeline A and Pipeline B."""

    model_config = ConfigDict(extra="forbid")

    point_id: str
    score: float
    payload: dict[str, Any]


def deterministic_point_id(key: str) -> str:
    """Map an arbitrary chunk/page key to a deterministic UUID5 string accepted by Qdrant."""
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, key))


def build_ocr_collection_kwargs(
    *,
    quantization: OcrQuantization = "scalar",
    m: int = 16,
    ef_construct: int = 128,
) -> dict[str, Any]:
    """Build Qdrant `create_collection` kwargs obeying `on_disk_payload=True` & quantization."""
    quant_cfg: Any = None
    vectors_on_disk = False
    if quantization == "scalar":
        vectors_on_disk = True
        quant_cfg = models.ScalarQuantization(
            scalar=models.ScalarQuantizationConfig(
                type=models.ScalarType.INT8,
                quantile=0.99,
                always_ram=True,
            )
        )
    elif quantization == "binary":
        vectors_on_disk = True
        quant_cfg = models.BinaryQuantization(
            binary=models.BinaryQuantizationConfig(always_ram=True)
        )

    return {
        "vectors_config": models.VectorParams(
            size=BGE_M3_EMBEDDING_DIM,
            distance=models.Distance.COSINE,
            on_disk=vectors_on_disk,
        ),
        "hnsw_config": models.HnswConfigDiff(m=m, ef_construct=ef_construct),
        "quantization_config": quant_cfg,
        "on_disk_payload": True,
    }


def build_vision_collection_kwargs(
    *,
    quantization: VisionQuantization = "binary",
    m: int = 0,
    ef_construct: int = 128,
) -> dict[str, Any]:
    """Build Qdrant `create_collection` kwargs for ColPali/ColQwen2 MaxSim multi-vectors."""
    quant_cfg: Any = None
    vectors_on_disk = False
    if quantization == "binary":
        vectors_on_disk = True
        quant_cfg = models.BinaryQuantization(
            binary=models.BinaryQuantizationConfig(always_ram=True)
        )

    return {
        "vectors_config": models.VectorParams(
            size=COLPALI_EMBEDDING_DIM,
            distance=models.Distance.COSINE,
            on_disk=vectors_on_disk,
            multivector_config=models.MultiVectorConfig(
                comparator=models.MultiVectorComparator.MAX_SIM
            ),
        ),
        "hnsw_config": models.HnswConfigDiff(m=m, ef_construct=ef_construct),
        "quantization_config": quant_cfg,
        "on_disk_payload": True,
    }


def parse_docker_mem_to_mb(raw_usage: str) -> float | None:
    """Parse first memory value of `docker stats --format '{{.MemUsage}}'` to MiB."""
    match = _MEM_USAGE_RE.search(raw_usage.split("/")[0].strip())
    if not match:
        return None
    val = float(match.group(1))
    unit = match.group(2).lower()
    if unit == "b":
        return val / (1024.0 * 1024.0)
    if unit in ("kib", "kb"):
        return val / 1024.0
    if unit in ("mib", "mb"):
        return val
    if unit in ("gib", "gb"):
        return val * 1024.0
    return None


def _parse_proc_status_vmrss_mb(status_text: str) -> float | None:
    """Extract `VmRSS` in MiB from Linux `/proc/<pid>/status` text."""
    match = _PROC_VMRSS_RE.search(status_text)
    if not match:
        return None
    return float(match.group(1)) / 1024.0


def measure_native_process_ram_mb(process_name: str = "qdrant") -> float | None:
    """Sum live RSS (MiB) across native Linux processes whose `comm` matches `process_name`."""
    proc_root = Path("/proc")
    if not proc_root.exists():
        return None
    total_mb = 0.0
    found = False
    try:
        entries = list(proc_root.iterdir())
    except OSError:
        return None
    for pid_dir in entries:
        if not pid_dir.name.isdigit():
            continue
        try:
            comm = (pid_dir / "comm").read_text(encoding="utf-8", errors="ignore").strip()
            if comm != process_name:
                continue
            status_text = (pid_dir / "status").read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        rss_mb = _parse_proc_status_vmrss_mb(status_text)
        if rss_mb is not None:
            total_mb += rss_mb
            found = True
    return total_mb if found else None


def measure_container_ram_mb(
    container_name: str = "findoc-qdrant",
    *,
    fallback_process_name: str | None = "qdrant",
) -> float | None:
    """Measure live Qdrant RSS (MiB) via `docker stats`, or native Linux `/proc` fallback."""
    proc: subprocess.CompletedProcess[str] | None = None
    try:
        proc = subprocess.run(
            ["docker", "stats", "--no-stream", "--format", "{{.MemUsage}}", container_name],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        proc = None
    if proc is not None and proc.returncode == 0 and proc.stdout.strip():
        parsed = parse_docker_mem_to_mb(proc.stdout.strip())
        if parsed is not None:
            return parsed
    if fallback_process_name is not None:
        return measure_native_process_ram_mb(fallback_process_name)
    return None


def restart_qdrant_container(
    container_name: str = "findoc-qdrant",
    *,
    ready_url: str = "http://127.0.0.1:6333/readyz",
    timeout_s: float = 60.0,
) -> None:
    """Restart Qdrant Docker container to purge OS page cache and block until `/readyz` == 200."""
    subprocess.run(["docker", "restart", container_name], check=True, timeout=30)
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            resp = httpx.get(ready_url, timeout=2.0)
            if resp.status_code == 200:
                time.sleep(1.0)
                return
        except Exception:  # noqa: BLE001
            pass
        time.sleep(1.0)
    raise RuntimeError(f"Qdrant container '{container_name}' failed readiness check after restart.")


class QdrantManager:
    """Lifecycle, upsert, search (`query_points`), and snapshot manager for FinDoc-VLM."""

    def __init__(
        self,
        url: str | None = None,
        *,
        api_key: str | None = None,
        timeout_s: int = 180,
    ) -> None:
        resolved_url = (url or os.environ.get("QDRANT_URL") or "http://127.0.0.1:6333").strip()
        resolved_key = (
            api_key if api_key is not None else os.environ.get("QDRANT_API_KEY", "").strip()
        )
        self.url = resolved_url
        self._is_in_memory = resolved_url == ":memory:"
        if self._is_in_memory:
            self.client = QdrantClient(location=":memory:")
        else:
            self.client = QdrantClient(
                url=resolved_url,
                api_key=resolved_key or None,
                timeout=timeout_s,
                check_compatibility=False,
            )

    def _build_filter(
        self,
        *,
        ticker: str | None = None,
        tickers: Sequence[str] | None = None,
        fiscal_year: int | None = None,
        pipeline_type: str | None = None,
        has_table: bool | None = None,
    ) -> models.Filter | None:
        must: list[models.Condition] = []
        if ticker:
            must.append(
                models.FieldCondition(
                    key="ticker", match=models.MatchValue(value=ticker.strip().upper())
                )
            )
        elif tickers:
            cleaned_tickers = [t.strip().upper() for t in tickers if t.strip()]
            if cleaned_tickers:
                must.append(
                    models.FieldCondition(
                        key="ticker", match=models.MatchAny(any=cleaned_tickers)
                    )
                )
        if fiscal_year is not None:
            must.append(
                models.FieldCondition(
                    key="fiscal_year", match=models.MatchValue(value=int(fiscal_year))
                )
            )
        if pipeline_type:
            must.append(
                models.FieldCondition(
                    key="pipeline_type", match=models.MatchValue(value=pipeline_type)
                )
            )
        if has_table is not None:
            must.append(
                models.FieldCondition(key="has_table", match=models.MatchValue(value=has_table))
            )
        return models.Filter(must=must) if must else None

    def delete_collection(self, collection_name: str) -> None:
        if self.client.collection_exists(collection_name):
            self.client.delete_collection(collection_name)

    def ensure_ocr_collection(
        self,
        *,
        collection_name: str = QDRANT_OCR_COLLECTION,
        quantization: OcrQuantization = "scalar",
        m: int = 16,
        ef_construct: int = 128,
        recreate: bool = False,
    ) -> None:
        if recreate:
            self.delete_collection(collection_name)
        if not self.client.collection_exists(collection_name):
            kwargs = build_ocr_collection_kwargs(
                quantization=quantization, m=m, ef_construct=ef_construct
            )
            self.client.create_collection(collection_name=collection_name, **kwargs)
            self._ensure_ocr_indexes(collection_name)

    def ensure_vision_collection(
        self,
        *,
        collection_name: str = QDRANT_VISION_COLLECTION,
        quantization: VisionQuantization = "binary",
        m: int = 0,
        ef_construct: int = 128,
        recreate: bool = False,
    ) -> None:
        if recreate:
            self.delete_collection(collection_name)
        if not self.client.collection_exists(collection_name):
            kwargs = build_vision_collection_kwargs(
                quantization=quantization, m=m, ef_construct=ef_construct
            )
            self.client.create_collection(collection_name=collection_name, **kwargs)
            self._ensure_vision_indexes(collection_name)

    def disable_hnsw_for_multivector(self, collection_name: str) -> None:
        """Disable HNSW graph build (`m=0`) on multi-vector collections using Binary SIMD scan."""
        if self._is_in_memory:
            return
        self.client.update_collection(
            collection_name=collection_name,
            hnsw_config=models.HnswConfigDiff(m=0),
        )

    def _create_indexes(
        self, collection_name: str, fields: Sequence[tuple[str, models.PayloadSchemaType]]
    ) -> None:
        if self._is_in_memory:
            return
        for field_name, schema_type in fields:
            self.client.create_payload_index(
                collection_name=collection_name,
                field_name=field_name,
                field_schema=schema_type,
                wait=True,
            )

    def _ensure_ocr_indexes(self, collection_name: str) -> None:
        self._create_indexes(
            collection_name,
            [
                ("doc_id", models.PayloadSchemaType.KEYWORD),
                ("ticker", models.PayloadSchemaType.KEYWORD),
                ("fiscal_year", models.PayloadSchemaType.INTEGER),
                ("page_num", models.PayloadSchemaType.INTEGER),
                ("pipeline_type", models.PayloadSchemaType.KEYWORD),
                ("has_table", models.PayloadSchemaType.BOOL),
                ("statement_type", models.PayloadSchemaType.KEYWORD),
            ],
        )

    def _ensure_vision_indexes(self, collection_name: str) -> None:
        self._create_indexes(
            collection_name,
            [
                ("doc_id", models.PayloadSchemaType.KEYWORD),
                ("ticker", models.PayloadSchemaType.KEYWORD),
                ("fiscal_year", models.PayloadSchemaType.INTEGER),
                ("page_num", models.PayloadSchemaType.INTEGER),
                ("pipeline_type", models.PayloadSchemaType.KEYWORD),
                ("table_complexity", models.PayloadSchemaType.KEYWORD),
            ],
        )

    def wait_for_collection_green(
        self, collection_name: str, *, timeout_s: float = 600.0
    ) -> int:
        if self._is_in_memory:
            return self.count_points(collection_name)
        now = time.monotonic()
        deadline = now + timeout_s
        last_log = now
        while time.monotonic() < deadline:
            info = self.client.get_collection(collection_name)
            if isinstance(info.optimizer_status, models.OptimizersStatusOneOf1):
                raise RuntimeError(
                    f"Qdrant optimizer error on '{collection_name}': "
                    f"{info.optimizer_status.error}"
                )
            if info.status == models.CollectionStatus.RED:
                raise RuntimeError(
                    f"Qdrant collection '{collection_name}' entered RED status "
                    f"(optimizer={info.optimizer_status!r})"
                )
            opt_ok = info.optimizer_status == models.OptimizersStatusOneOf.OK
            if info.status == models.CollectionStatus.GREEN and opt_ok:
                return int(info.indexed_vectors_count or 0)
            curr = time.monotonic()
            if curr - last_log >= 30.0:
                print(
                    f"[Qdrant] waiting for '{collection_name}': status={info.status.value} "
                    f"points={info.points_count} indexed={info.indexed_vectors_count}",
                    flush=True,
                )
                last_log = curr
            time.sleep(0.5)
        raise TimeoutError(
            f"Collection '{collection_name}' did not reach GREEN within {timeout_s}s"
        )

    def count_points(self, collection_name: str) -> int:
        res = self.client.count(collection_name=collection_name, exact=True)
        return int(res.count)

    def upsert_ocr_chunks(
        self,
        items: Sequence[tuple[str, list[float], OcrChunkPayload]],
        *,
        collection_name: str = QDRANT_OCR_COLLECTION,
        batch_size: int = 256,
    ) -> int:
        total = 0
        for start in range(0, len(items), batch_size):
            batch = items[start : start + batch_size]
            points = [
                models.PointStruct(
                    id=deterministic_point_id(point_key),
                    vector=vec,
                    payload=payload.model_dump(mode="json"),
                )
                for point_key, vec, payload in batch
            ]
            self.client.upsert(collection_name=collection_name, points=points, wait=True)
            total += len(points)
        return total

    def upsert_vision_pages(
        self,
        items: Sequence[tuple[str, list[list[float]], VisionPagePayload]],
        *,
        collection_name: str = QDRANT_VISION_COLLECTION,
        batch_size: int = 16,
    ) -> int:
        total = 0
        for start in range(0, len(items), batch_size):
            batch = items[start : start + batch_size]
            points = [
                models.PointStruct(
                    id=deterministic_point_id(point_key),
                    vector=multi_vec,
                    payload=payload.model_dump(mode="json"),
                )
                for point_key, multi_vec, payload in batch
            ]
            self.client.upsert(collection_name=collection_name, points=points, wait=True)
            total += len(points)
        return total

    def search_ocr(
        self,
        query_vector: Sequence[float],
        *,
        collection_name: str = QDRANT_OCR_COLLECTION,
        top_k: int = 10,
        ticker: str | None = None,
        tickers: Sequence[str] | None = None,
        fiscal_year: int | None = None,
        has_table: bool | None = None,
        exact: bool = False,
        quantization: OcrQuantization = "scalar",
        oversampling: float = 3.0,
        rescore: bool = True,
    ) -> list[RetrievalHit]:
        q_filter = self._build_filter(
            ticker=ticker, tickers=tickers, fiscal_year=fiscal_year, has_table=has_table
        )
        search_params: models.SearchParams | None = None
        if not self._is_in_memory:
            if exact:
                search_params = models.SearchParams(exact=True)
            elif quantization in ("scalar", "binary"):
                search_params = models.SearchParams(
                    quantization=models.QuantizationSearchParams(
                        rescore=rescore,
                        oversampling=oversampling if quantization == "binary" else None,
                    )
                )
        resp = self.client.query_points(
            collection_name=collection_name,
            query=list(query_vector),
            query_filter=q_filter,
            search_params=search_params,
            limit=top_k,
            with_payload=True,
        )
        return [
            RetrievalHit(point_id=str(pt.id), score=float(pt.score), payload=dict(pt.payload or {}))
            for pt in resp.points
        ]

    def search_vision(
        self,
        query_multivector: Sequence[Sequence[float]],
        *,
        collection_name: str = QDRANT_VISION_COLLECTION,
        top_k: int = 10,
        ticker: str | None = None,
        tickers: Sequence[str] | None = None,
        fiscal_year: int | None = None,
        oversampling: float = 3.0,
        rescore: bool = True,
    ) -> list[RetrievalHit]:
        q_filter = self._build_filter(
            ticker=ticker, tickers=tickers, fiscal_year=fiscal_year
        )
        search_params: models.SearchParams | None = (
            None
            if self._is_in_memory
            else models.SearchParams(
                quantization=models.QuantizationSearchParams(
                    rescore=rescore,
                    oversampling=oversampling,
                )
            )
        )
        resp = self.client.query_points(
            collection_name=collection_name,
            query=[list(v) for v in query_multivector],
            query_filter=q_filter,
            search_params=search_params,
            limit=top_k,
            with_payload=True,
        )
        return [
            RetrievalHit(point_id=str(pt.id), score=float(pt.score), payload=dict(pt.payload or {}))
            for pt in resp.points
        ]

    def create_and_download_snapshot(self, collection_name: str, out_dir: Path) -> Path:
        """Create a Qdrant snapshot via HTTP REST and download it locally."""
        if self._is_in_memory:
            raise RuntimeError("Cannot create downloadable snapshot from ':memory:' QdrantClient.")
        snap_desc = self.client.create_snapshot(collection_name=collection_name, wait=True)
        if snap_desc is None:
            raise RuntimeError(f"Qdrant returned None snapshot descriptor for {collection_name}")
        out_dir.mkdir(parents=True, exist_ok=True)
        dest = out_dir / snap_desc.name
        snap_url = (
            f"{self.url.rstrip('/')}/collections/{collection_name}/snapshots/{snap_desc.name}"
        )
        headers: dict[str, str] = {}
        api_key = os.environ.get("QDRANT_API_KEY", "").strip()
        if api_key:
            headers["api-key"] = api_key
        with (
            httpx.Client(timeout=600.0) as http,
            http.stream("GET", snap_url, headers=headers) as r,
        ):
            r.raise_for_status()
            tmp = dest.with_suffix(".snapshot.tmp")
            with tmp.open("wb") as fh:
                for chunk in r.iter_bytes(chunk_size=4_194_304):
                    fh.write(chunk)
            tmp.replace(dest)
        return dest

    def restore_snapshot_file(self, collection_name: str, snapshot_path: Path) -> None:
        """Restore a `.snapshot` archive into a running Qdrant server via HTTP upload."""
        if self._is_in_memory:
            raise RuntimeError("Cannot restore snapshot into ':memory:' QdrantClient.")
        upload_url = (
            f"{self.url.rstrip('/')}/collections/{collection_name}/snapshots/upload?wait=true"
        )
        headers: dict[str, str] = {}
        api_key = os.environ.get("QDRANT_API_KEY", "").strip()
        if api_key:
            headers["api-key"] = api_key
        with snapshot_path.open("rb") as fh, httpx.Client(timeout=300.0) as http:
            resp = http.post(
                upload_url,
                headers=headers,
                files={"snapshot": (snapshot_path.name, fh, "application/octet-stream")},
            )
            resp.raise_for_status()
