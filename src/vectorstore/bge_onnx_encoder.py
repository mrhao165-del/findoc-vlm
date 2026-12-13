"""Zero-PyTorch BGE-M3 ONNX INT8 query/chunk encoder & FP32 parity verifier."""

from __future__ import annotations

import argparse
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort  # type: ignore[import-untyped]
from tokenizers import Tokenizer

from src.contracts.constants import BGE_M3_EMBEDDING_DIM
from src.data.hf_utils import retry_hf_download

DEFAULT_INT8_REPO = "Xenova/bge-m3"
DEFAULT_INT8_MODEL_FILE = "onnx/model_quantized.onnx"
PARITY_MIN_COSINE_FLOOR = 0.975
PARITY_MEAN_COSINE_FLOOR = 0.980
DEFAULT_FP32_REPO = "BAAI/bge-m3"
DEFAULT_FP32_MODEL_FILE = "onnx/model.onnx"
DEFAULT_FP32_DATA_FILE = "onnx/model.onnx_data"

SAMPLE_PARITY_QUERIES: tuple[str, ...] = (
    "Doanh thu thuần và lợi nhuận gộp năm 2024 của Vinamilk là bao nhiêu?",
    "Tổng tài sản ngắn hạn tại ngày 31/12/2024 trên bảng cân đối kế toán của TPBank.",
    "Lưu chuyển tiền thuần từ hoạt động kinh doanh quý 4 năm 2023 của PV Drilling.",
    "Tổng nợ phải trả và vốn chủ sở hữu của Tập đoàn Hòa Phát năm 2024.",
    "Chi phí tài chính và chi phí lãi vay của FPT trong báo cáo hợp nhất.",
    "Tiền và các khoản tương đương tiền cuối kỳ của Chứng khoán SSI.",
    "Tỷ lệ an toàn vốn và dư nợ cho vay khách hàng của Ngân hàng TMCP Á Châu ACB.",
    "Thu nhập lãi thuần và chi phí dự phòng rủi ro tín dụng năm 2024 của Vietcombank.",
    "Giá trị hàng tồn kho ròng và dự phòng giảm giá hàng tồn kho của Masan.",
    "Tài sản cố định hữu hình nguyên giá và giá trị hao mòn lũy kế của Vietjet Air.",
    "Lợi nhuận sau thuế thu nhập doanh nghiệp của cổ đông công ty mẹ Vingroup.",
    "Khoản phải thu ngắn hạn của khách hàng và người mua trả tiền trước của PVS.",
    "Vốn điều lệ và thặng dư vốn cổ phần trên bảng cân đối kế toán năm 2023.",
    "Dòng tiền thuần từ hoạt động đầu tư và chi đầu tư xây dựng cơ bản dở dang.",
    "Thuyết minh vay và nợ thuê tài chính ngắn hạn bằng đồng VND.",
    "Chi phí bán hàng và chi phí quản lý doanh nghiệp quý 2 năm 2025.",
    "Tổng doanh thu hoạt động môi giới chứng khoán của VNDirect.",
    "Lãi cơ bản trên cổ phiếu EPS năm 2024 của Hóa chất Đức Giang.",
    "Khấu hao tài sản cố định trong kỳ theo báo cáo lưu chuyển tiền tệ gián tiếp.",
    "Giá trị hợp đồng xây dựng dở dang và doanh thu chưa thực hiện dài hạn.",
)


def pool_cls_and_normalize(
    outputs: Sequence[np.ndarray],
    output_names: Sequence[str],
) -> np.ndarray:
    """Extract BGE-M3 CLS token (`[:, 0, :]`) or sentence embedding and L2-normalize."""
    selected: np.ndarray | None = None
    # Select explicit pre-pooled `dense_vecs` first (`gpahal` exports dense+sparse+colbert).
    for name, arr in zip(output_names, outputs, strict=True):
        if name == "dense_vecs" and arr.ndim == 2 and arr.shape[1] == BGE_M3_EMBEDDING_DIM:
            selected = arr
            break
    # BGE-M3 `1_Pooling/config.json` uses `pooling_mode_cls_token=True`.
    # Prefer raw 3D hidden states CLS token for exact parity across Optimum/Xenova exports.
    if selected is None:
        for name, arr in zip(output_names, outputs, strict=True):
            if arr.ndim == 3 and name in ("token_embeddings", "last_hidden_state"):
                selected = arr[:, 0, :]
                break
    if selected is None:
        for arr in outputs:
            if arr.ndim == 2 and arr.shape[1] == BGE_M3_EMBEDDING_DIM:
                selected = arr
                break
    if selected is None:
        for arr in outputs:
            if arr.ndim == 3 and arr.shape[2] == BGE_M3_EMBEDDING_DIM:
                selected = arr[:, 0, :]
                break
    if selected is None:
        raise RuntimeError(f"Unsupported BGE-M3 ONNX output shapes: {[a.shape for a in outputs]}")

    vec = selected.astype(np.float32, copy=False)
    norms = np.linalg.norm(vec, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    return np.asarray(vec / norms, dtype=np.float32)


def _locate_local_fp32_onnx() -> tuple[Path, Path] | None:
    """Locate locally cached official `BAAI/bge-m3` FP32 ONNX without downloading 2.27 GB."""
    candidate_roots = [
        Path(os.environ.get("HF_HUB_CACHE", "")),
        Path(os.environ.get("HF_HOME", "")) / "hub" if os.environ.get("HF_HOME") else None,
        Path("D:/AI/huggingface/hub"),
    ]
    for root in candidate_roots:
        if root is None or not str(root) or not root.exists():
            continue
        model_dir = root / "models--BAAI--bge-m3" / "snapshots"
        if not model_dir.exists():
            continue
        for snap in sorted(model_dir.iterdir()):
            onnx_file = snap / "onnx" / "model.onnx"
            data_file = snap / "onnx" / "model.onnx_data"
            tok_file = snap / "tokenizer.json"
            if onnx_file.exists() and data_file.exists() and tok_file.exists():
                return onnx_file, tok_file
    return None


class BgeM3OnnxEncoder:
    """Lightweight CPU ONNX Runtime encoder for `BAAI/bge-m3` (1024-dim normalized vectors)."""

    def __init__(
        self,
        *,
        model_path: Path | None = None,
        tokenizer_path: Path | None = None,
        repo_id: str = DEFAULT_INT8_REPO,
        model_filename: str = DEFAULT_INT8_MODEL_FILE,
        max_length: int = 512,
        intra_op_threads: int = 4,
    ) -> None:
        if model_path is None:
            model_path = retry_hf_download(repo_id, model_filename, repo_type="model")
        if tokenizer_path is None:
            try:
                tokenizer_path = retry_hf_download(repo_id, "tokenizer.json", repo_type="model")
            except Exception:  # noqa: BLE001
                tokenizer_path = retry_hf_download(
                    DEFAULT_FP32_REPO, "tokenizer.json", repo_type="model"
                )

        self.model_path = model_path
        self.tokenizer_path = tokenizer_path
        self.max_length = max_length

        self.tokenizer = Tokenizer.from_file(str(tokenizer_path))
        pad_id = self.tokenizer.token_to_id("<pad>")
        if pad_id is None:
            raise ValueError(f"Tokenizer {tokenizer_path} missing XLM-R '<pad>' token.")
        self.tokenizer.enable_truncation(max_length=max_length)
        self.tokenizer.enable_padding(pad_id=int(pad_id), pad_token="<pad>")

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = intra_op_threads
        sess_opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(model_path), sess_options=sess_opts, providers=["CPUExecutionProvider"]
        )
        self.input_names = {inp.name for inp in self.session.get_inputs()}
        self.output_names = [out.name for out in self.session.get_outputs()]

    def encode(self, texts: Sequence[str], *, batch_size: int = 16) -> np.ndarray:
        """Encode sequences into L2-normalized float32 `(N, 1024)` via length-sorted batching."""
        if not texts:
            return np.zeros((0, BGE_M3_EMBEDDING_DIM), dtype=np.float32)

        total = len(texts)
        out = np.empty((total, BGE_M3_EMBEDDING_DIM), dtype=np.float32)
        # Sort by char length so short chunks are not padded to long chunks in the same batch
        order = (
            sorted(range(total), key=lambda idx: len(texts[idx]))
            if total > batch_size
            else list(range(total))
        )

        processed = 0
        for start in range(0, total, batch_size):
            batch_idx = order[start : start + batch_size]
            batch_texts = [texts[i] for i in batch_idx]
            encoded = self.tokenizer.encode_batch(batch_texts)
            input_ids = np.array([e.ids for e in encoded], dtype=np.int64)
            attention_mask = np.array([e.attention_mask for e in encoded], dtype=np.int64)

            feeds: dict[str, Any] = {"input_ids": input_ids}
            if "attention_mask" in self.input_names:
                feeds["attention_mask"] = attention_mask
            if "token_type_ids" in self.input_names:
                feeds["token_type_ids"] = np.zeros_like(input_ids, dtype=np.int64)

            outputs = self.session.run(self.output_names, feeds)
            emb = pool_cls_and_normalize(outputs, self.output_names)
            out[batch_idx] = emb
            processed += len(batch_idx)
            if total >= 200 and (processed % 256 == 0 or processed == total):
                print(f"[BGE-M3 ONNX] encoded {processed}/{total}", flush=True)

        return out


def verify_encoder_parity(
    fp32_encoder: BgeM3OnnxEncoder,
    int8_encoder: BgeM3OnnxEncoder,
    queries: Sequence[str] = SAMPLE_PARITY_QUERIES,
) -> dict[str, Any]:
    """Compare cosine similarity between FP32 and ONNX INT8 encoders on sample queries."""
    v_fp32 = fp32_encoder.encode(queries, batch_size=8)
    v_int8 = int8_encoder.encode(queries, batch_size=8)
    cosines = np.sum(v_fp32 * v_int8, axis=1)
    min_cos = float(np.min(cosines))
    mean_cos = float(np.mean(cosines))
    max_cos = float(np.max(cosines))
    return {
        "num_queries": len(queries),
        "min_cosine": round(min_cos, 6),
        "mean_cosine": round(mean_cos, 6),
        "max_cosine": round(max_cos, 6),
        "passed": min_cos >= PARITY_MIN_COSINE_FLOOR and mean_cos >= PARITY_MEAN_COSINE_FLOOR,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="BGE-M3 ONNX INT8 encoder & parity verification.")
    parser.add_argument("--verify-parity", action="store_true")
    parser.add_argument("--int8-repo", type=str, default=DEFAULT_INT8_REPO)
    parser.add_argument("--int8-file", type=str, default=DEFAULT_INT8_MODEL_FILE)
    args = parser.parse_args()

    int8_enc = BgeM3OnnxEncoder(repo_id=args.int8_repo, model_filename=args.int8_file)
    if args.verify_parity:
        located = _locate_local_fp32_onnx()
        if located is not None:
            fp32_onnx, fp32_tok = located
        else:
            fp32_tok = retry_hf_download(DEFAULT_FP32_REPO, "tokenizer.json", repo_type="model")
            retry_hf_download(DEFAULT_FP32_REPO, DEFAULT_FP32_DATA_FILE, repo_type="model")
            fp32_onnx = retry_hf_download(
                DEFAULT_FP32_REPO, DEFAULT_FP32_MODEL_FILE, repo_type="model"
            )
        fp32_enc = BgeM3OnnxEncoder(model_path=fp32_onnx, tokenizer_path=fp32_tok)
        report = verify_encoder_parity(fp32_enc, int8_enc)
        print(f"BGE-M3 ONNX INT8 Parity Report: {report}")
        if not report["passed"]:
            raise SystemExit(
                f"Parity FAILED: min={report['min_cosine']} (floor {PARITY_MIN_COSINE_FLOOR}), "
                f"mean={report['mean_cosine']} (floor {PARITY_MEAN_COSINE_FLOOR})"
            )
    else:
        vecs = int8_enc.encode(SAMPLE_PARITY_QUERIES[:2])
        print(f"Encoded 2 sample queries cleanly: shape={vecs.shape}, dtype={vecs.dtype}")


if __name__ == "__main__":
    main()
