"""Shared GPU precision guards, pixel locks, real Qwen2.5-VL token filtering, and SFT builders."""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path
from typing import Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field
from tokenizers import Tokenizer

from benchmarks.eval_extraction import EXTRACTION_PROMPT
from src.contracts.accounting_verifier import AccountingCheckStatus, verify_accounting
from src.contracts.constants import IMAGE_DPI, VLM_MAX_PIXELS, VLM_MIN_PIXELS
from src.contracts.financial import FinancialExtraction
from src.contracts.provenance import normalize_cross_platform_path, resolve_mlflow_tracking_uri
from src.data.group_split import compute_group_id
from src.data.hf_utils import retry_hf_download

ModelSize = Literal["3b", "7b"]
QuantMethod = Literal["fp8", "awq", "none"]

QWEN25_VL_MODELS: dict[ModelSize, str] = {
    "3b": "Qwen/Qwen2.5-VL-3B-Instruct",
    "7b": "Qwen/Qwen2.5-VL-7B-Instruct",
}
UNSLOTH_QWEN25_VL_MODELS: dict[ModelSize, str] = {
    "3b": "unsloth/Qwen2.5-VL-3B-Instruct",
    "7b": "unsloth/Qwen2.5-VL-7B-Instruct",
}

DEFAULT_TOKENIZER_REPO = QWEN25_VL_MODELS["3b"]
QWEN_INSTRUCTION_PART = "<|im_start|>user\n"
QWEN_RESPONSE_PART = "<|im_start|>assistant\n"

DEFAULT_MAX_TARGET_TOKENS = 3600
DEFAULT_L4_MAX_SEQ_LENGTH = 6144
DEFAULT_T4_MAX_SEQ_LENGTH = 4096
DEFAULT_CHAT_OVERHEAD_TOKENS = 48

# Keep lm_head + full Qwen2.5-VL vision encoder + multimodal merger in untouched BF16
FP8_VISION_SAFE_IGNORE: tuple[str, ...] = (
    "lm_head",
    "re:.*visual.*",
    "re:visual.*",
    "re:model.visual.*",
)

_CKPT_RE = re.compile(r"^checkpoint-(\d+)$")


class TrainingGPUConfig(BaseModel):
    """Validated GPU runtime configuration enforcing Turing T4 vs Ada/Ampere precision contracts."""

    model_config = ConfigDict(extra="forbid")

    device_name: str
    vram_gb: float = Field(..., gt=0.0)
    cc_major: int = Field(..., ge=0)
    cc_minor: int = Field(..., ge=0)
    dtype: Literal["float16", "bfloat16"]
    fp16: bool
    bf16: bool
    supports_fp8: bool
    gpu_label: str


class TokenCounter(Protocol):
    """Minimal protocol for text + image token counting (real Qwen tokenizer or test double)."""

    def count_text_tokens(self, text: str) -> int: ...

    def estimate_visual_tokens(self, image_path: Path) -> int: ...

    def estimate_sample_tokens(
        self, image_path: Path, prompt: str, target_text: str
    ) -> dict[str, int]: ...


def compute_percentiles(values: list[int]) -> dict[str, int]:
    """Compute exact integer quantiles (`count`, `min`, `p50`, `p75`, `p90`, `p95`, `max`)."""
    if not values:
        return {"count": 0, "min": 0, "p50": 0, "p75": 0, "p90": 0, "p95": 0, "max": 0}
    s = sorted(values)
    n = len(s)

    def _q(p: float) -> int:
        idx = min(n - 1, max(0, int(round(p * (n - 1)))))
        return int(s[idx])

    return {
        "count": n,
        "min": int(s[0]),
        "p50": _q(0.50),
        "p75": _q(0.75),
        "p90": _q(0.90),
        "p95": _q(0.95),
        "max": int(s[-1]),
    }


def resolve_training_gpu_config(
    *,
    requested_dtype: Literal["auto", "float16", "bfloat16"] = "auto",
    requested_quant: QuantMethod = "none",
    min_vram_gb: float = 12.0,
    device_probe: tuple[str, float, int, int] | None = None,
) -> TrainingGPUConfig:
    """Enforce CUDA VRAM floor and Turing T4 vs L4/A100 precision rules (NEVER silent CPU)."""
    if device_probe is not None:
        name, vram_gb, cc_major, cc_minor = device_probe
    else:
        try:
            import torch  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "PyTorch + Unsloth are not installed in this environment. "
                "Run Phase 3 training on Google Colab Pro L4/T4 via "
                "`notebooks/02_colab_train_sft_dpo.ipynb`."
            ) from exc

        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA GPU is required for Qwen2.5-VL SFT/DPO/quantization. "
                "Per AGENTS.md, refusing CPU/mock fallback — use Colab Pro L4."
            )
        props = torch.cuda.get_device_properties(0)
        name = str(props.name)
        vram_gb = float(props.total_memory) / float(1024**3)
        cc_major = int(props.major)
        cc_minor = int(props.minor)

    if vram_gb < min_vram_gb:
        raise RuntimeError(
            f"GPU '{name}' provides only {vram_gb:.2f} GiB VRAM (< {min_vram_gb:.1f} GiB min). "
            "Local RTX 3050 (4 GB) cannot train or merge 3B/7B VLMs; use Colab Pro L4/A100."
        )

    supports_bf16 = cc_major >= 8
    supports_fp8 = (cc_major, cc_minor) >= (8, 9)

    if requested_dtype == "bfloat16" and not supports_bf16:
        raise ValueError(
            f"GPU '{name}' (cc {cc_major}.{cc_minor}) does NOT support native bfloat16. "
            "Turing T4 must strictly use float16."
        )
    if requested_quant == "fp8" and not supports_fp8:
        raise ValueError(
            f"GPU '{name}' (cc {cc_major}.{cc_minor}) lacks native FP8 Tensor Cores "
            "(requires Ada/Hopper cc >= 8.9 such as Colab L4). Use `--quant-method awq` instead."
        )

    if requested_dtype == "auto":
        dtype: Literal["float16", "bfloat16"] = "bfloat16" if supports_bf16 else "float16"
    elif requested_dtype == "float16":
        dtype = "float16"
    else:
        dtype = "bfloat16"

    name_clean = "-".join(name.split())
    return TrainingGPUConfig(
        device_name=name,
        vram_gb=round(vram_gb, 2),
        cc_major=cc_major,
        cc_minor=cc_minor,
        dtype=dtype,
        fp16=(dtype == "float16"),
        bf16=(dtype == "bfloat16"),
        supports_fp8=supports_fp8,
        gpu_label=f"{name_clean}-{max(1, round(vram_gb))}GB",
    )


def resolve_hf_token(*, required: bool = False) -> str | None:
    """Resolve Hugging Face token from environment (`HF_TOKEN` or `HUGGINGFACE_HUB_TOKEN`)."""
    tok = (
        os.environ.get("HF_TOKEN")
        or os.environ.get("HUGGINGFACE_HUB_TOKEN")
        or ""
    ).strip()
    if required and not tok:
        raise RuntimeError(
            "HF_TOKEN is missing from environment / Colab Secrets. "
            "Set a write-scoped HF_TOKEN before pushing quantized weights."
        )
    return tok or None


def resolve_image_path(raw_path: str | Path, *, repo_root: Path | None = None) -> Path:
    """Normalize cross-platform manifest path and resolve relative to `repo_root` when needed."""
    p = normalize_cross_platform_path(raw_path)
    if p.exists() or p.is_absolute() or repo_root is None:
        return p
    candidate = repo_root / p
    return candidate if candidate.exists() else p


class QwenTokenCounter:
    """Zero-PyTorch real Qwen2.5-VL text + visual patch token estimator."""

    def __init__(self, tokenizer_source: str = DEFAULT_TOKENIZER_REPO) -> None:
        src_path = Path(tokenizer_source)
        if src_path.is_file():
            tok_file = src_path
        elif src_path.is_dir() and (src_path / "tokenizer.json").is_file():
            tok_file = src_path / "tokenizer.json"
        else:
            tok_file = retry_hf_download(tokenizer_source, "tokenizer.json", repo_type="model")
        self.tokenizer_source = tokenizer_source
        self._tokenizer = Tokenizer.from_file(str(tok_file))

    def count_text_tokens(self, text: str) -> int:
        ids = list(self._tokenizer.encode(text, add_special_tokens=False).ids)
        return len(ids)

    def estimate_visual_tokens(self, image_path: Path) -> int:
        from PIL import Image

        if not image_path.exists():
            raise FileNotFoundError(f"Missing image for token counting: {image_path}")
        with Image.open(image_path) as im:
            w, h = int(im.size[0]), int(im.size[1])
        px = w * h
        if px > VLM_MAX_PIXELS:
            raise ValueError(
                f"Image {image_path} pixels={px} exceeds VLM_MAX_PIXELS={VLM_MAX_PIXELS} "
                f"(IMAGE_DPI={IMAGE_DPI}, VLM_MIN_PIXELS={VLM_MIN_PIXELS})"
            )
        # Qwen2.5-VL groups 2x2 patches of 14x14 pixels -> 1 visual token per 28x28 block
        return int(max(1, ((w + 27) // 28) * ((h + 27) // 28)))

    def estimate_sample_tokens(
        self, image_path: Path, prompt: str, target_text: str
    ) -> dict[str, int]:
        prompt_toks = self.count_text_tokens(prompt)
        visual_toks = self.estimate_visual_tokens(image_path)
        target_toks = self.count_text_tokens(target_text)
        total_toks = prompt_toks + visual_toks + target_toks + DEFAULT_CHAT_OVERHEAD_TOKENS
        return {
            "prompt_tokens": prompt_toks,
            "visual_tokens": visual_toks,
            "target_tokens": target_toks,
            "total_tokens": total_toks,
        }


def serialize_compact_extraction(ext: FinancialExtraction) -> str:
    """Serialize validated `FinancialExtraction` to compact single-line JSON."""
    return json.dumps(ext.model_dump(mode="json"), ensure_ascii=False, separators=(",", ":"))


def stratified_limit_records(
    records: list[dict[str, Any]],
    limit: int | None,
    *,
    key_field: str = "statement_type",
) -> list[dict[str, Any]]:
    """Deterministic round-robin sampling so `--mode smoke` covers Vietnamese tables & invoices."""
    if limit is None or limit >= len(records):
        return list(records)
    if limit <= 0:
        return []

    buckets: dict[str, list[dict[str, Any]]] = {}
    for rec in records:
        bkey = str(rec.get(key_field) or rec.get("source") or "other")
        buckets.setdefault(bkey, []).append(rec)

    # Prioritize Vietnamese financial statement buckets ahead of retail invoices
    priority = {
        "balance_sheet": 0,
        "income_statement": 1,
        "cash_flow": 2,
        "financial_note": 3,
        "other": 4,
        "invoice": 5,
    }
    ordered_keys = sorted(buckets.keys(), key=lambda k: (priority.get(k, 3), k))
    selected: list[dict[str, Any]] = []
    depth = 0
    while len(selected) < limit:
        progressed = False
        for k in ordered_keys:
            bucket = buckets[k]
            if depth < len(bucket):
                selected.append(bucket[depth])
                progressed = True
                if len(selected) >= limit:
                    break
        if not progressed:
            break
        depth += 1
    return selected


def build_sft_records(
    manifest_path: Path,
    *,
    token_counter: TokenCounter,
    max_target_tokens: int = DEFAULT_MAX_TARGET_TOKENS,
    max_seq_length: int = DEFAULT_L4_MAX_SEQ_LENGTH,
    exclude_gt_mismatch: bool = True,
    limit: int | None = None,
    repo_root: Path | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build length-filtered, accounting-verified SFT samples without mid-JSON truncation."""
    if not manifest_path.exists():
        raise FileNotFoundError(f"SFT manifest not found: {manifest_path}")
    obj = json.loads(manifest_path.read_text(encoding="utf-8"))
    raw_records: list[dict[str, Any]] = list(obj.get("records", []))

    eligible_kept: list[dict[str, Any]] = []
    skipped_unlabeled = 0
    skipped_mismatch = 0
    skipped_over_target = 0
    skipped_over_seq = 0
    all_target_tokens: list[int] = []
    all_total_tokens: list[int] = []

    for rec in raw_records:
        gt_raw = rec.get("gt_extraction")
        if gt_raw is None:
            skipped_unlabeled += 1
            continue

        gt_ext = FinancialExtraction.model_validate(gt_raw)
        acc = verify_accounting(gt_ext)
        if exclude_gt_mismatch and acc.status == AccountingCheckStatus.MISMATCH:
            skipped_mismatch += 1
            continue

        img_path = resolve_image_path(rec["image_path"], repo_root=repo_root)
        target_json = serialize_compact_extraction(gt_ext)
        toks = token_counter.estimate_sample_tokens(img_path, EXTRACTION_PROMPT, target_json)
        t_tok = toks["target_tokens"]
        tot_tok = toks["total_tokens"]
        all_target_tokens.append(t_tok)
        all_total_tokens.append(tot_tok)

        if t_tok > max_target_tokens:
            skipped_over_target += 1
            continue
        if tot_tok > max_seq_length:
            skipped_over_seq += 1
            continue

        eligible_kept.append(
            {
                "record_id": str(rec["record_id"]),
                "group_id": compute_group_id(rec),
                "doc_id": str(rec.get("doc_id") or rec["record_id"]),
                "source": str(rec.get("source") or ""),
                "image_path": normalize_cross_platform_path(rec["image_path"]).as_posix(),
                "resolved_image_path": str(img_path),
                "image_sha256": str(rec.get("image_sha256") or ""),
                "statement_type": gt_ext.statement_type.value,
                "accounting_status": acc.status.value,
                "prompt": EXTRACTION_PROMPT,
                "target_json": target_json,
                "target_tokens": t_tok,
                "visual_tokens": toks["visual_tokens"],
                "total_tokens": tot_tok,
            }
        )

    kept = stratified_limit_records(eligible_kept, limit, key_field="statement_type")
    kept_target_tokens = [int(r["target_tokens"]) for r in kept]
    kept_total_tokens = [int(r["total_tokens"]) for r in kept]

    stats: dict[str, Any] = {
        "manifest": str(manifest_path),
        "manifest_sha256": str(obj.get("manifest_sha256") or ""),
        "total_manifest_records": len(raw_records),
        "labeled_eligible": len(all_target_tokens),
        "eligible_within_token_bounds": len(eligible_kept),
        "kept_count": len(kept),
        "skipped_unlabeled": skipped_unlabeled,
        "skipped_gt_mismatch": skipped_mismatch,
        "skipped_over_target_tokens": skipped_over_target,
        "skipped_over_seq_length": skipped_over_seq,
        "max_target_tokens": max_target_tokens,
        "max_seq_length": max_seq_length,
        "all_target_tokens_pct": compute_percentiles(all_target_tokens),
        "all_total_tokens_pct": compute_percentiles(all_total_tokens),
        "kept_target_tokens_pct": compute_percentiles(kept_target_tokens),
        "kept_total_tokens_pct": compute_percentiles(kept_total_tokens),
    }
    return kept, stats


def to_unsloth_vision_sample(image: Any, prompt: str, assistant_json: str) -> dict[str, Any]:
    """Build Unsloth `FastVisionModel` conversation structure with `[image, text]` M-RoPE parity."""
    return {
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": prompt},
                ],
            },
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": assistant_json},
                ],
            },
        ]
    }


def lock_processor_pixel_bounds(processor: Any) -> None:
    """Stamp `VLM_MIN_PIXELS` and `VLM_MAX_PIXELS` onto processors (v4 mutable & v5 read-only)."""
    img_proc = getattr(processor, "image_processor", processor)
    for attr, val in (("min_pixels", VLM_MIN_PIXELS), ("max_pixels", VLM_MAX_PIXELS)):
        if hasattr(img_proc, attr):
            try:
                setattr(img_proc, attr, val)
            except AttributeError:
                if hasattr(img_proc, "__dict__"):
                    img_proc.__dict__[attr] = val
    size_attr = getattr(img_proc, "size", None)
    if isinstance(size_attr, dict):
        if "shortest_edge" in size_attr:
            size_attr["shortest_edge"] = VLM_MIN_PIXELS
        if "longest_edge" in size_attr:
            size_attr["longest_edge"] = VLM_MAX_PIXELS
        if "min_pixels" in size_attr:
            size_attr["min_pixels"] = VLM_MIN_PIXELS
        if "max_pixels" in size_attr:
            size_attr["max_pixels"] = VLM_MAX_PIXELS


def find_latest_checkpoint(checkpoint_dir: Path | None) -> str | None:
    """Return latest `checkpoint-<step>` directory path inside `checkpoint_dir`, else None."""
    if checkpoint_dir is None or not checkpoint_dir.exists():
        return None
    best_step = -1
    best_path: Path | None = None
    for child in checkpoint_dir.iterdir():
        if not child.is_dir():
            continue
        m = _CKPT_RE.match(child.name)
        if m:
            step = int(m.group(1))
            if step > best_step:
                best_step = step
                best_path = child
    return str(best_path) if best_path is not None else None


def setup_mlflow_experiment(
    *,
    repo_root: Path,
    experiment_name: str,
) -> tuple[Any, bool]:
    """Configure DagsHub MLflow URI (or automatic local/Drive fallback) and set experiment."""
    import mlflow

    uri, used_local = resolve_mlflow_tracking_uri(repo_root)
    if used_local:
        print(f"[MLflow] DagsHub credentials unset; falling back to local store: {uri}")
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(experiment_name)
    return mlflow, used_local


def inspect_split_token_distributions(
    *,
    splits_dir: Path,
    max_target_tokens: int = DEFAULT_MAX_TARGET_TOKENS,
    max_seq_length: int = DEFAULT_L4_MAX_SEQ_LENGTH,
    tokenizer_source: str = DEFAULT_TOKENIZER_REPO,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Compute real Qwen2.5-VL token distributions across `train`, `val`, and `test` manifests."""
    counter = QwenTokenCounter(tokenizer_source=tokenizer_source)
    summary: dict[str, Any] = {}
    for split_name in ("train", "val", "test"):
        mpath = splits_dir / f"{split_name}_manifest.json"
        if not mpath.exists():
            continue
        _, stats = build_sft_records(
            mpath,
            token_counter=counter,
            max_target_tokens=max_target_tokens,
            max_seq_length=max_seq_length,
            exclude_gt_mismatch=(split_name != "test"),
            repo_root=repo_root,
        )
        summary[split_name] = stats
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Training token inspection & GPU contract check.")
    parser.add_argument("--inspect-tokens", action="store_true")
    parser.add_argument("--splits-dir", type=Path, default=Path("data/processed/splits"))
    parser.add_argument("--max-target-tokens", type=int, default=DEFAULT_MAX_TARGET_TOKENS)
    parser.add_argument("--max-seq-length", type=int, default=DEFAULT_L4_MAX_SEQ_LENGTH)
    parser.add_argument("--tokenizer-repo", type=str, default=DEFAULT_TOKENIZER_REPO)
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[2]
    if args.inspect_tokens:
        report = inspect_split_token_distributions(
            splits_dir=repo_root / args.splits_dir
            if not args.splits_dir.is_absolute()
            else args.splits_dir,
            max_target_tokens=args.max_target_tokens,
            max_seq_length=args.max_seq_length,
            tokenizer_source=args.tokenizer_repo,
            repo_root=repo_root,
        )
        print(json.dumps(report, indent=2))
        return

    cfg = resolve_training_gpu_config()
    print(json.dumps(cfg.model_dump(mode="json"), indent=2))


if __name__ == "__main__":
    main()
