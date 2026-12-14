"""Unit & contract tests for Qdrant schemas, MaxSim, BGE-M3 ONNX parity, and VRAM guardrails."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError
from qdrant_client import models

from benchmarks.ablation_retrieval import (
    compute_mrr_at_k,
    compute_recall_at_k,
    deduplicate_hits_to_pages,
    detect_runtime_gpu_label,
)
from benchmarks.bench_qdrant_scale import compute_topk_overlap_recall
from src.contracts.constants import (
    BGE_M3_EMBEDDING_DIM,
    COLPALI_EMBEDDING_DIM,
    QDRANT_OCR_COLLECTION,
    QDRANT_VISION_COLLECTION,
)
from src.contracts.provenance import resolve_mlflow_tracking_uri
from src.data.build_retrieval_queries import _format_alias_display, clean_metric_concept
from src.ingestion.vision_pipeline import select_vision_device_and_dtype
from src.vectorstore.bge_onnx_encoder import (
    DEFAULT_INT8_MODEL_FILE,
    DEFAULT_INT8_REPO,
    PARITY_MEAN_COSINE_FLOOR,
    PARITY_MIN_COSINE_FLOOR,
    BgeM3OnnxEncoder,
    _locate_local_fp32_onnx,
    pool_cls_and_normalize,
    verify_encoder_parity,
)
from src.vectorstore.qdrant_manager import (
    OcrChunkPayload,
    QdrantManager,
    RetrievalHit,
    VisionPagePayload,
    _parse_proc_status_vmrss_mb,
    build_ocr_collection_kwargs,
    build_vision_collection_kwargs,
    deterministic_point_id,
    parse_docker_mem_to_mb,
)


def test_qdrant_collection_contracts_enforce_on_disk_payload_and_quantization() -> None:
    fp32_cfg = build_ocr_collection_kwargs(quantization="none")
    assert fp32_cfg["on_disk_payload"] is True
    assert fp32_cfg["vectors_config"].size == BGE_M3_EMBEDDING_DIM
    assert fp32_cfg["vectors_config"].on_disk is False
    assert fp32_cfg["quantization_config"] is None
    assert fp32_cfg["hnsw_config"].m == 16
    assert fp32_cfg["hnsw_config"].ef_construct == 128

    scalar_cfg = build_ocr_collection_kwargs(quantization="scalar")
    assert scalar_cfg["on_disk_payload"] is True
    assert scalar_cfg["vectors_config"].on_disk is True
    assert isinstance(scalar_cfg["quantization_config"], models.ScalarQuantization)
    assert scalar_cfg["quantization_config"].scalar.type == models.ScalarType.INT8
    assert scalar_cfg["quantization_config"].scalar.quantile == pytest.approx(0.99)
    assert scalar_cfg["quantization_config"].scalar.always_ram is True

    binary_cfg = build_ocr_collection_kwargs(quantization="binary")
    assert binary_cfg["on_disk_payload"] is True
    assert binary_cfg["vectors_config"].on_disk is True
    assert isinstance(binary_cfg["quantization_config"], models.BinaryQuantization)
    assert binary_cfg["quantization_config"].binary.always_ram is True

    vision_cfg = build_vision_collection_kwargs(quantization="binary")
    assert vision_cfg["on_disk_payload"] is True
    assert vision_cfg["vectors_config"].size == COLPALI_EMBEDDING_DIM
    assert vision_cfg["vectors_config"].on_disk is True
    assert (
        vision_cfg["vectors_config"].multivector_config.comparator
        == models.MultiVectorComparator.MAX_SIM
    )
    assert vision_cfg["hnsw_config"].m == 0
    assert isinstance(vision_cfg["quantization_config"], models.BinaryQuantization)


def test_qdrant_payload_models_forbid_extra_keys() -> None:
    valid_ocr = OcrChunkPayload(
        doc_id="VNM_2024",
        ticker="VNM",
        fiscal_year=2024,
        page_num=12,
        chunk_index=0,
        has_table=True,
        statement_type="balance_sheet",
        text_markdown="| A | 100 |",
    )
    assert valid_ocr.pipeline_type == "ocr"

    with pytest.raises(ValidationError):
        OcrChunkPayload(
            doc_id="VNM_2024",
            ticker="VNM",
            fiscal_year=2024,
            page_num=12,
            chunk_index=0,
            has_table=True,
            statement_type="balance_sheet",
            text_markdown="| A | 100 |",
            extra_bogus="nope",  # type: ignore[call-arg]
        )

    with pytest.raises(ValidationError):
        VisionPagePayload(
            doc_id="VNM_2024",
            ticker="VNM",
            fiscal_year=2024,
            page_num=12,
            image_uri="data/img.png",
            image_sha256="abc",
            unknown_field=123,  # type: ignore[call-arg]
        )


def test_qdrant_manager_in_memory_ocr_filter_exact_and_vision_maxsim() -> None:
    mgr = QdrantManager(url=":memory:")
    mgr.ensure_ocr_collection(quantization="scalar", recreate=True)
    mgr.ensure_vision_collection(quantization="binary", recreate=True)

    v_vnm = [1.0] + [0.0] * (BGE_M3_EMBEDDING_DIM - 1)
    v_hpg = [0.0, 1.0] + [0.0] * (BGE_M3_EMBEDDING_DIM - 2)
    p1 = OcrChunkPayload(
        doc_id="VNM_2024",
        ticker="VNM",
        fiscal_year=2024,
        page_num=3,
        chunk_index=0,
        has_table=True,
        statement_type="balance_sheet",
        text_markdown="Tổng tài sản VNM 2024",
        record_id="vnm_p3",
    )
    p2 = OcrChunkPayload(
        doc_id="HPG_2024",
        ticker="HPG",
        fiscal_year=2024,
        page_num=5,
        chunk_index=0,
        has_table=True,
        statement_type="balance_sheet",
        text_markdown="Tổng tài sản HPG 2024",
        record_id="hpg_p5",
    )
    inserted = mgr.upsert_ocr_chunks(
        [("k1", v_vnm, p1), ("k2", v_hpg, p2)], collection_name=QDRANT_OCR_COLLECTION
    )
    assert inserted == 2
    assert mgr.count_points(QDRANT_OCR_COLLECTION) == 2

    # Metadata filter isolates ticker strictly & exact=True works
    hits = mgr.search_ocr(
        v_vnm, collection_name=QDRANT_OCR_COLLECTION, ticker="VNM", top_k=5, exact=True
    )
    assert len(hits) == 1
    assert hits[0].payload["record_id"] == "vnm_p3"
    assert deterministic_point_id("k1") == hits[0].point_id

    # Multi-vector MaxSim test
    mv1 = [
        [1.0] + [0.0] * (COLPALI_EMBEDDING_DIM - 1),
        [0.0, 1.0] + [0.0] * (COLPALI_EMBEDDING_DIM - 2),
    ]
    vp1 = VisionPagePayload(
        doc_id="VNM_2024",
        ticker="VNM",
        fiscal_year=2024,
        page_num=3,
        image_uri="data/vnm_p3.png",
        image_sha256="sha1",
        table_complexity="nested_or_scanned",
        record_id="vnm_p3",
    )
    mgr.upsert_vision_pages([("vk1", mv1, vp1)], collection_name=QDRANT_VISION_COLLECTION)
    vhits = mgr.search_vision(
        [[1.0] + [0.0] * (COLPALI_EMBEDDING_DIM - 1)],
        collection_name=QDRANT_VISION_COLLECTION,
        top_k=5,
    )
    assert len(vhits) == 1
    assert vhits[0].payload["pipeline_type"] == "vision"


def test_retrieval_metrics_page_dedup_and_query_sanitizer() -> None:
    hits = [
        RetrievalHit(point_id="a", score=0.95, payload={"record_id": "page_1"}),
        RetrievalHit(point_id="b", score=0.90, payload={"record_id": "page_1"}),
        RetrievalHit(point_id="c", score=0.80, payload={"record_id": "page_2"}),
    ]
    pages = deduplicate_hits_to_pages(hits, top_k=5)
    assert pages == ["page_1", "page_2"]
    assert compute_recall_at_k(pages, {"page_2"}, 1) == pytest.approx(0.0)
    assert compute_recall_at_k(pages, {"page_2"}, 2) == pytest.approx(1.0)
    assert compute_mrr_at_k(pages, {"page_2"}, 5) == pytest.approx(0.5)
    overlap = compute_topk_overlap_recall(["1", "2", "3"], ["2", "3", "4", "5"], k=10)
    assert overlap == pytest.approx(0.5)

    assert clean_metric_concept("I. Tài sản ngắn hạn (xem thuyết minh 5)") == "Tài sản ngắn hạn"
    assert clean_metric_concept("1.Tiền thu từ đi vay") == "Tiền thu từ đi vay"
    assert clean_metric_concept("a) Ngắn hạn") is None
    assert clean_metric_concept("Tổng cộng") is None
    assert _format_alias_display("pv drilling") == "PV Drilling"
    assert parse_docker_mem_to_mb("153.6MiB / 1.5GiB") == pytest.approx(153.6)
    assert parse_docker_mem_to_mb("1.25GiB / 1.5GiB") == pytest.approx(1280.0)


def test_mlflow_fallback_sets_allow_file_store_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    monkeypatch.delenv("MLFLOW_ALLOW_FILE_STORE", raising=False)
    uri, used_local = resolve_mlflow_tracking_uri(tmp_path)
    assert used_local is True
    assert uri.startswith("file://")
    import os

    assert os.environ.get("MLFLOW_ALLOW_FILE_STORE") == "true"


def test_vision_pipeline_refuses_cpu_or_low_vram_without_mocking() -> None:
    # Local Windows has either no CUDA in `.venv` or RTX 3050 4 GB (< 8 GB min) -> MUST fail fast
    with pytest.raises(RuntimeError):
        select_vision_device_and_dtype(min_vram_gb=8.0)


def test_bge_cls_pooling_and_l2_normalization() -> None:
    tok_emb = np.array(
        [[[3.0, 4.0] + [0.0] * (BGE_M3_EMBEDDING_DIM - 2), [99.0] * BGE_M3_EMBEDDING_DIM]],
        dtype=np.float32,
    )
    out = pool_cls_and_normalize([tok_emb], ["token_embeddings"])
    assert out.shape == (1, BGE_M3_EMBEDDING_DIM)
    assert out[0, 0] == pytest.approx(0.6)
    assert out[0, 1] == pytest.approx(0.8)
    assert float(np.linalg.norm(out[0])) == pytest.approx(1.0)


def test_live_bge_onnx_int8_vs_fp32_parity_when_local_weights_exist() -> None:
    located = _locate_local_fp32_onnx()
    if located is None:
        pytest.skip("Local BGE-M3 FP32 ONNX weights not present (e.g. GitHub Actions runner).")
    fp32_onnx, fp32_tok = located
    from huggingface_hub import hf_hub_download

    try:
        int8_model = Path(
            hf_hub_download(
                DEFAULT_INT8_REPO,
                DEFAULT_INT8_MODEL_FILE,
                repo_type="model",
                local_files_only=True,
            )
        )
        int8_tok = Path(
            hf_hub_download(
                DEFAULT_INT8_REPO,
                "tokenizer.json",
                repo_type="model",
                local_files_only=True,
            )
        )
    except Exception:  # noqa: BLE001
        pytest.skip("Xenova/bge-m3 ONNX quantized model not cached locally yet.")
    int8_enc = BgeM3OnnxEncoder(model_path=int8_model, tokenizer_path=int8_tok)
    fp32_enc = BgeM3OnnxEncoder(model_path=fp32_onnx, tokenizer_path=fp32_tok)
    report = verify_encoder_parity(fp32_enc, int8_enc)
    assert report["min_cosine"] >= PARITY_MIN_COSINE_FLOOR
    assert report["mean_cosine"] >= PARITY_MEAN_COSINE_FLOOR
    assert report["passed"] is True


def test_parse_proc_status_vmrss_mb_and_lazy_eval_init() -> None:
    sample_status = "Name:\tqdrant\nState:\tS (sleeping)\nVmRSS:\t  524288 kB\nThreads:\t12\n"
    assert _parse_proc_status_vmrss_mb(sample_status) == pytest.approx(512.0)
    assert _parse_proc_status_vmrss_mb("Name:\tqdrant\nThreads:\t4\n") is None

    import importlib
    import sys

    # Remove previously loaded eval/apted modules cleanly to verify lazy `src.eval.__init__`
    for mod_name in list(sys.modules):
        if mod_name == "apted" or mod_name.startswith("src.eval"):
            sys.modules.pop(mod_name, None)

    norm_mod = importlib.import_module("src.eval.vn_number_normalizer")
    assert hasattr(norm_mod, "normalize_vn_number")
    assert "src.eval.teds" not in sys.modules
    assert "apted" not in sys.modules


def test_embed_corpus_b_to_npy_preserves_order_and_syncs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import gzip
    import json
    from collections.abc import Sequence

    import src.ingestion.embed_corpus_b as embed_mod

    class _DummyEncoder:
        max_length = 512

        def encode(self, texts: Sequence[str], *, batch_size: int = 64) -> np.ndarray:
            arr = np.zeros((len(texts), BGE_M3_EMBEDDING_DIM), dtype=np.float32)
            for row_i, txt in enumerate(texts):
                arr[row_i, 0] = float(txt.split("_")[-1])
            return arr

    monkeypatch.setattr(embed_mod, "build_dense_encoder", lambda _mode: _DummyEncoder())

    chunks_gz = tmp_path / "corpus_b_chunks.jsonl.gz"
    with gzip.open(chunks_gz, "wt", encoding="utf-8") as fh:
        for i in range(10):
            fh.write(json.dumps({"text_markdown": f"chunk_{i}"}) + "\n")

    out_npy = tmp_path / "corpus_b_embeddings_fp16.npy"
    meta_json = tmp_path / "corpus_b_embed_meta.json"
    sync_dir = tmp_path / "drive_sync"

    meta = embed_mod.embed_corpus_b_to_npy(
        chunks_path=chunks_gz,
        output_npy=out_npy,
        meta_path=meta_json,
        mode="smoke",
        batch_size=2,
        encoder_mode="torch_fp16",
        sync_dir=sync_dir,
    )
    assert meta["num_vectors"] == 10
    assert meta["max_seq_length"] == 512
    assert meta["batch_size"] == 2

    loaded = np.load(out_npy)
    assert loaded.shape == (10, BGE_M3_EMBEDDING_DIM)
    assert loaded.dtype == np.float16
    assert np.allclose(loaded[:, 0], np.arange(10, dtype=np.float16))

    assert (sync_dir / out_npy.name).exists()
    assert (sync_dir / meta_json.name).exists()
    assert (sync_dir / chunks_gz.name).exists()


def test_ocr_cache_store_skips_truncated_trailing_json_line(tmp_path: Path) -> None:
    import json

    from src.ingestion.ocr_pipeline import OcrCacheStore

    cache_path = tmp_path / "pipeline_a_ocr_cache.jsonl"
    valid_row = {
        "record_id": "vietfintab_VNM_2024_1",
        "image_sha256": "deadbeef",
        "engine_used": "docling",
        "chars": 12,
        "markdown": "| A | 1 |",
    }
    cache_path.write_text(
        json.dumps(valid_row) + '\n{"record_id": "broken',
        encoding="utf-8",
    )

    store = OcrCacheStore(cache_path)
    loaded = store.get("deadbeef")
    assert loaded is not None
    assert loaded["record_id"] == "vietfintab_VNM_2024_1"
    # Verify corrupted trailing fragment was cleaned so appending next entry stays valid JSONL
    store.put_and_append({**valid_row, "image_sha256": "cafebabe", "record_id": "rec_2"})
    lines = [ln for ln in cache_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == 2
    assert json.loads(lines[1])["image_sha256"] == "cafebabe"


def test_detect_runtime_gpu_and_vision_batch_auto_selection(tmp_path: Path) -> None:
    from collections.abc import Sequence

    from PIL import Image

    from src.ingestion.vision_pipeline import run_vision_pipeline

    assert detect_runtime_gpu_label("Colab-L4-24GB") == "Colab-L4-24GB"
    auto_label = detect_runtime_gpu_label("auto")
    assert isinstance(auto_label, str) and len(auto_label) > 0

    img_path = tmp_path / "p1.png"
    Image.new("RGB", (280, 280), color="white").save(img_path)
    seen_batches: list[int] = []

    class _DummyVisionEncoder:
        recommended_batch_size = 2

        def encode_images(
            self, image_paths: Sequence[Path], *, batch_size: int = 4
        ) -> list[list[list[float]]]:
            seen_batches.append(batch_size)
            return [[[1.0] + [0.0] * (COLPALI_EMBEDDING_DIM - 1)] for _ in image_paths]

        def encode_queries(
            self, queries: Sequence[str], *, batch_size: int = 8
        ) -> list[list[list[float]]]:
            return [[[1.0] + [0.0] * (COLPALI_EMBEDDING_DIM - 1)] for _ in queries]

        def peak_vram_gib(self) -> float:
            return 9.5

    mgr = QdrantManager(url=":memory:")
    records = [
        {
            "record_id": f"rec_{i}",
            "doc_id": "VNM_2024",
            "company_ticker": "VNM",
            "fiscal_year": 2024,
            "page_num": i + 1,
            "image_path": str(img_path),
            "table_complexity": "nested_or_scanned",
        }
        for i in range(3)
    ]
    dummy_enc = _DummyVisionEncoder()
    stats = run_vision_pipeline(
        records,
        qdrant=mgr,
        encoder=dummy_enc,
        recreate_collection=True,
        batch_size=None,
    )
    assert seen_batches == [2, 2]
    assert stats["pages_indexed"] == 3
    assert stats["peak_vram_gib"] == pytest.approx(9.5)

    reused_stats = run_vision_pipeline(
        records,
        qdrant=mgr,
        encoder=dummy_enc,
        recreate_collection=True,
        batch_size=None,
        reuse_existing=True,
    )
    assert seen_batches == [2, 2]
    assert reused_stats["reused_existing_index"] is True
    assert reused_stats["pages_indexed"] == 3


def test_strip_zero_pad_vectors_and_resolve_local_processor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import huggingface_hub

    from src.ingestion.vision_pipeline import (
        _strip_zero_pad_vectors,
        resolve_local_processor_source,
    )

    assert _strip_zero_pad_vectors([[0.0, 0.0], [0.5, -0.5], [0.0, 0.0]]) == [[0.5, -0.5]]
    assert _strip_zero_pad_vectors([[0.0, 0.0], [0.0, 0.0]]) == [[0.0, 0.0], [0.0, 0.0]]
    assert _strip_zero_pad_vectors([]) == []

    assert resolve_local_processor_source(str(tmp_path)) == str(tmp_path)

    captured: dict[str, object] = {}

    def _fake_snapshot(repo_id: str, **kwargs: object) -> str:
        captured["repo_id"] = repo_id
        captured["ignore_patterns"] = kwargs.get("ignore_patterns")
        return "/tmp/fake-colqwen2-snap"

    monkeypatch.setattr(huggingface_hub, "snapshot_download", _fake_snapshot)
    assert resolve_local_processor_source("vidore/colqwen2-v1.0") == "/tmp/fake-colqwen2-snap"
    assert captured["repo_id"] == "vidore/colqwen2-v1.0"
    assert captured["ignore_patterns"] == ["*.safetensors", "*.bin", "*.pt"]


def test_wait_for_collection_green_fails_fast_on_optimizer_error_and_red() -> None:
    from types import SimpleNamespace
    from typing import Any, cast

    class _FakeClient:
        def __init__(self, responses: list[Any]) -> None:
            self._responses = list(responses)

        def get_collection(self, _collection_name: str) -> Any:
            return self._responses.pop(0)

    mgr = object.__new__(QdrantManager)
    mgr._is_in_memory = False

    mgr.client = cast(
        Any,
        _FakeClient(
            [
                SimpleNamespace(
                    status=models.CollectionStatus.GREEN,
                    optimizer_status=models.OptimizersStatusOneOf.OK,
                    indexed_vectors_count=2545,
                    points_count=2545,
                )
            ]
        ),
    )
    assert mgr.wait_for_collection_green("findoc_vision_pages", timeout_s=5.0) == 2545

    mgr.client = cast(
        Any,
        _FakeClient(
            [
                SimpleNamespace(
                    status=models.CollectionStatus.YELLOW,
                    optimizer_status=models.OptimizersStatusOneOf1(error="disk full"),
                    indexed_vectors_count=0,
                    points_count=10,
                )
            ]
        ),
    )
    with pytest.raises(RuntimeError, match="disk full"):
        mgr.wait_for_collection_green("findoc_vision_pages", timeout_s=5.0)

    mgr.client = cast(
        Any,
        _FakeClient(
            [
                SimpleNamespace(
                    status=models.CollectionStatus.RED,
                    optimizer_status=models.OptimizersStatusOneOf.OK,
                    indexed_vectors_count=0,
                    points_count=10,
                )
            ]
        ),
    )
    with pytest.raises(RuntimeError, match="RED"):
        mgr.wait_for_collection_green("findoc_vision_pages", timeout_s=5.0)
