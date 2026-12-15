"""Unsloth Vision QLoRA SFT CLI for Qwen2.5-VL-3B/7B with Assistant-Only Loss Masking."""

from __future__ import annotations

import argparse
import inspect
import json
import math
import os
import shutil
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from src.contracts.constants import VLM_MAX_PIXELS, VLM_MIN_PIXELS
from src.data.mine_dpo_pairs import assert_zero_test_leakage
from src.training.common import (
    DEFAULT_L4_MAX_SEQ_LENGTH,
    DEFAULT_MAX_TARGET_TOKENS,
    QWEN25_VL_MODELS,
    QWEN_INSTRUCTION_PART,
    QWEN_RESPONSE_PART,
    UNSLOTH_QWEN25_VL_MODELS,
    QwenTokenCounter,
    build_sft_records,
    find_latest_checkpoint,
    lock_processor_pixel_bounds,
    resolve_hf_token,
    resolve_training_gpu_config,
    setup_mlflow_experiment,
    to_unsloth_vision_sample,
)


def assert_has_trainable_parameters(model: Any, *, context: str = "model") -> int:
    """Fail fast if 0 parameters have `requires_grad=True` (prevents silent frozen-adapter runs)."""
    trainable = sum(
        int(p.numel()) for p in model.parameters() if getattr(p, "requires_grad", False)
    )
    if trainable <= 0:
        raise RuntimeError(
            f"{context} has 0 trainable parameters (`requires_grad=True`). "
            "Check LoRA adapter initialization / `is_trainable=True`."
        )
    return trainable


def ensure_amp_compatible_param_dtypes(
    model: Any,
    *,
    fp16: bool,
    dtype_module: Any | None = None,
) -> dict[str, int]:
    """Ensure Turing T4 (`fp16=True` + GradScaler) has zero BFloat16/FP16 trainable weights.

    PyTorch's `GradScaler.unscale_` raises `NotImplementedError` on `bfloat16` gradients and
    `ValueError` on `float16` gradients; trainable LoRA parameters MUST be `float32` while
    any frozen `bfloat16` parameters/buffers are cast to `float16` for cc < 8.0 GPUs.
    """
    if not fp16:
        return {"trainable_cast_fp32": 0, "frozen_bf16_cast_fp16": 0, "buffers_bf16_cast_fp16": 0}

    mod: Any = dtype_module
    if mod is None:
        import torch as _torch  # type: ignore[import-not-found]

        mod = _torch

    fp32_dt = mod.float32
    fp16_dt = mod.float16
    bf16_dt = mod.bfloat16

    trainable_cast = 0
    frozen_cast = 0
    buffers_cast = 0

    for p in model.parameters():
        p_dtype = getattr(p, "dtype", None)
        if getattr(p, "requires_grad", False):
            if p_dtype in (bf16_dt, fp16_dt):
                p.data = p.data.to(fp32_dt)
                trainable_cast += 1
        elif p_dtype == bf16_dt:
            p.data = p.data.to(fp16_dt)
            frozen_cast += 1

    if hasattr(model, "buffers"):
        for buf in model.buffers():
            if getattr(buf, "dtype", None) == bf16_dt:
                buf.data = buf.data.to(fp16_dt)
                buffers_cast += 1

    bad_trainable = [
        getattr(p, "dtype", None)
        for p in model.parameters()
        if getattr(p, "requires_grad", False) and getattr(p, "dtype", None) in (bf16_dt, fp16_dt)
    ]
    if bad_trainable:
        raise RuntimeError(
            f"Found {len(bad_trainable)} trainable non-FP32 params under fp16 GradScaler: "
            f"{bad_trainable[:3]}"
        )
    return {
        "trainable_cast_fp32": trainable_cast,
        "frozen_bf16_cast_fp16": frozen_cast,
        "buffers_bf16_cast_fp16": buffers_cast,
    }


def stamp_preprocessor_pixel_config(export_dir: Path) -> None:
    """Write locked `VLM_MIN_PIXELS` and `VLM_MAX_PIXELS` into `preprocessor_config.json`."""
    prep_path = export_dir / "preprocessor_config.json"
    if not prep_path.is_file():
        return
    prep = json.loads(prep_path.read_text(encoding="utf-8"))
    if isinstance(prep, dict):
        prep["min_pixels"] = VLM_MIN_PIXELS
        prep["max_pixels"] = VLM_MAX_PIXELS
        size_cfg = prep.get("size")
        if isinstance(size_cfg, dict):
            if "shortest_edge" in size_cfg:
                size_cfg["shortest_edge"] = VLM_MIN_PIXELS
            if "longest_edge" in size_cfg:
                size_cfg["longest_edge"] = VLM_MAX_PIXELS
            if "min_pixels" in size_cfg:
                size_cfg["min_pixels"] = VLM_MIN_PIXELS
            if "max_pixels" in size_cfg:
                size_cfg["max_pixels"] = VLM_MAX_PIXELS
        prep_path.write_text(json.dumps(prep, indent=2), encoding="utf-8")


_V4_SYNC_CONFIG_FILES: tuple[str, ...] = (
    "config.json",
    "generation_config.json",
    "preprocessor_config.json",
    "chat_template.json",
    "tokenizer_config.json",
    "tokenizer.json",
    "vocab.json",
    "merges.txt",
)


def sanitize_tokenizer_config_for_v4(export_dir: Path) -> None:
    """Convert `transformers v5` list-typed `extra_special_tokens` and drop `processor_config`."""
    v5_proc = export_dir / "processor_config.json"
    if v5_proc.is_file():
        v5_proc.unlink()

    tok_cfg_path = export_dir / "tokenizer_config.json"
    if tok_cfg_path.is_file():
        cfg = json.loads(tok_cfg_path.read_text(encoding="utf-8"))
        if isinstance(cfg, dict) and isinstance(cfg.get("extra_special_tokens"), list):
            cfg["extra_special_tokens"] = {}
            tok_cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")


def sync_v4_compatible_configs(
    export_dir: Path,
    base_repo_id: str,
    *,
    hf_token: str | None = None,
) -> list[str]:
    """Restore canonical v4-compatible Qwen2.5-VL configs after Unsloth/transformers-v5 merge."""
    from huggingface_hub import snapshot_download

    snap_dir: Path
    try:
        snap_dir = Path(
            snapshot_download(
                base_repo_id,
                allow_patterns=["*.json", "*.txt"],
                local_files_only=True,
                token=hf_token,
            )
        )
    except Exception:  # noqa: BLE001
        snap_dir = Path(
            snapshot_download(
                base_repo_id,
                allow_patterns=["*.json", "*.txt"],
                token=hf_token,
            )
        )

    copied: list[str] = []
    for fname in _V4_SYNC_CONFIG_FILES:
        src = snap_dir / fname
        if src.is_file():
            shutil.copy2(src, export_dir / fname)
            copied.append(fname)

    sanitize_tokenizer_config_for_v4(export_dir)
    stamp_preprocessor_pixel_config(export_dir)
    return copied


def _to_int_list(seq: Any) -> list[int]:
    if hasattr(seq, "detach") and hasattr(seq, "tolist"):
        return [int(x) for x in seq.detach().cpu().tolist()]
    if hasattr(seq, "tolist"):
        return [int(x) for x in seq.tolist()]
    return [int(x) for x in seq]


def verify_assistant_only_loss_mask(
    batch: dict[str, Any],
    tokenizer: Any,
    *,
    prompt_guard_text: str = "Vietnamese financial document extraction engine",
) -> dict[str, int]:
    """Verify prompt & vision tokens have `label == -100` and ONLY assistant JSON computes loss."""
    if "input_ids" not in batch or "labels" not in batch:
        raise AssertionError(
            f"Collated SFT batch missing `input_ids` or `labels`: keys={list(batch.keys())}"
        )
    input_ids = _to_int_list(batch["input_ids"][0])
    labels = _to_int_list(batch["labels"][0])
    if len(input_ids) != len(labels) or not input_ids:
        raise AssertionError(
            f"Mismatched or empty input_ids/labels lengths: {len(input_ids)} vs {len(labels)}"
        )

    masked_count = sum(1 for lbl in labels if lbl == -100)
    supervised_indices = [idx for idx, lbl in enumerate(labels) if lbl != -100]
    if masked_count == 0:
        raise AssertionError(
            "Loss masking failed: ZERO tokens have label == -100 (prompt tokens are leaking!)."
        )
    if not supervised_indices:
        raise AssertionError(
            "Loss masking failed: ZERO supervised tokens (`label != -100`) — "
            "assistant response marker did not match or target was truncated."
        )

    # Every special vision token MUST remain masked out of loss computation
    vision_special_tokens = ("<|vision_start|>", "<|image_pad|>", "<|vision_end|>")
    vision_token_ids: set[int] = set()
    if hasattr(tokenizer, "convert_tokens_to_ids"):
        for tok in vision_special_tokens:
            tid = tokenizer.convert_tokens_to_ids(tok)
            if isinstance(tid, int) and tid >= 0:
                vision_token_ids.add(tid)

    for tok_id, lbl in zip(input_ids, labels, strict=True):
        if tok_id in vision_token_ids and lbl != -100:
            raise AssertionError(
                f"Vision placeholder token id={tok_id} leaked into loss (`label={lbl}` != -100)."
            )

    first_sup_idx = supervised_indices[0]
    if any(lbl != -100 for lbl in labels[:first_sup_idx]):
        raise AssertionError("Non-masked token found prior to assistant turn boundary.")

    for idx in supervised_indices:
        if labels[idx] != input_ids[idx]:
            raise AssertionError(
                f"Misaligned supervised label at index {idx}: "
                f"label={labels[idx]} != input_id={input_ids[idx]}"
            )

    supervised_token_ids = [input_ids[i] for i in supervised_indices]
    if hasattr(tokenizer, "decode"):
        decoded_sup = str(tokenizer.decode(supervised_token_ids, skip_special_tokens=False))
        if prompt_guard_text in decoded_sup:
            raise AssertionError(
                "Prompt text leaked into supervised assistant tokens during SFT collation."
            )

    return {
        "total_tokens": len(input_ids),
        "masked_tokens": masked_count,
        "supervised_tokens": len(supervised_indices),
        "first_supervised_index": first_sup_idx,
    }


class LazyVisionSftDataset:
    """Lazy map-style SFT dataset avoiding PyArrow nested-PIL errors & RAM spikes."""

    def __init__(self, records: Sequence[dict[str, Any]]) -> None:
        self.records = list(records)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        from PIL import Image

        rec = self.records[idx]
        with Image.open(rec["resolved_image_path"]) as im:
            img = im.convert("RGB")
        return to_unsloth_vision_sample(img, rec["prompt"], rec["target_json"])


def build_sft_trainer_kwargs(
    sft_trainer_cls: Any,
    sft_config_cls: Any,
    *,
    model: Any,
    tokenizer: Any,
    collator: Any,
    train_dataset: Any,
    base_config_kwargs: dict[str, Any],
) -> tuple[Any, dict[str, Any]]:
    """Build `SFTConfig` & `SFTTrainer` kwargs compatible across `trl<0.15` and `trl>=0.15`."""
    cfg_params = inspect.signature(sft_config_cls.__init__).parameters
    cfg_kwargs = dict(base_config_kwargs)
    if "max_seq_length" not in cfg_params and "max_length" in cfg_params:
        if "max_seq_length" in cfg_kwargs:
            cfg_kwargs["max_length"] = cfg_kwargs.pop("max_seq_length")
    elif "max_seq_length" not in cfg_params:
        cfg_kwargs.pop("max_seq_length", None)

    sft_args = sft_config_cls(**cfg_kwargs)
    tr_params = inspect.signature(sft_trainer_cls.__init__).parameters
    tr_kwargs: dict[str, Any] = {
        "model": model,
        "data_collator": collator,
        "train_dataset": train_dataset,
        "args": sft_args,
    }
    if "processing_class" in tr_params:
        tr_kwargs["processing_class"] = tokenizer
    else:
        tr_kwargs["tokenizer"] = tokenizer
    return sft_args, tr_kwargs


def main() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    load_dotenv(repo_root / ".env", override=False)

    parser = argparse.ArgumentParser(description="Unsloth Vision QLoRA SFT CLI (Qwen2.5-VL).")
    parser.add_argument("--mode", choices=["smoke", "full"], default="smoke")
    parser.add_argument("--model-size", choices=["3b", "7b"], default="3b")
    parser.add_argument("--base-model", type=str, default=None)
    parser.add_argument(
        "--manifest", type=Path, default=Path("data/processed/splits/train_manifest.json")
    )
    parser.add_argument(
        "--val-manifest", type=Path, default=Path("data/processed/splits/val_manifest.json")
    )
    parser.add_argument(
        "--test-manifest", type=Path, default=Path("data/processed/splits/test_manifest.json")
    )
    parser.add_argument("--checkpoint-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--save-merged-dir", type=Path, default=None)
    parser.add_argument("--save-steps", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--max-seq-length", type=int, default=DEFAULT_L4_MAX_SEQ_LENGTH)
    parser.add_argument("--max-target-tokens", type=int, default=DEFAULT_MAX_TARGET_TOKENS)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--mlflow", action="store_true")
    args = parser.parse_args()

    model_id = args.base_model or UNSLOTH_QWEN25_VL_MODELS[args.model_size]
    tok_repo = QWEN25_VL_MODELS[args.model_size]
    manifest_path = args.manifest if args.manifest.is_absolute() else repo_root / args.manifest
    test_path = (
        args.test_manifest if args.test_manifest.is_absolute() else repo_root / args.test_manifest
    )
    val_path = (
        args.val_manifest if args.val_manifest.is_absolute() else repo_root / args.val_manifest
    )
    out_dir = args.output_dir or (
        repo_root / "outputs" / f"sft_{args.model_size}_{args.mode}"
    )
    ckpt_dir = args.checkpoint_dir or (out_dir / "checkpoints")
    eff_limit = args.limit if args.limit is not None else (20 if args.mode == "smoke" else None)
    eff_max_steps = args.max_steps if args.max_steps is not None else (
        10 if args.mode == "smoke" else -1
    )
    eff_save_steps = args.save_steps if args.save_steps is not None else (
        5 if args.mode == "smoke" else 50
    )

    counter = QwenTokenCounter(tokenizer_source=tok_repo)
    sft_records, train_stats = build_sft_records(
        manifest_path,
        token_counter=counter,
        max_target_tokens=args.max_target_tokens,
        max_seq_length=args.max_seq_length,
        exclude_gt_mismatch=True,
        limit=eff_limit,
        repo_root=repo_root,
    )
    if not sft_records:
        raise RuntimeError(f"Zero SFT records remained after filtering from {manifest_path}.")

    leak_report = assert_zero_test_leakage(
        sft_records,
        test_manifest_path=test_path,
        val_manifest_path=val_path,
    )

    if args.dry_run:
        dry_summary = {
            "dry_run": True,
            "mode": args.mode,
            "model_size": args.model_size,
            "model_id": model_id,
            "max_steps": eff_max_steps,
            "save_steps": eff_save_steps,
            "lora_r": args.lora_r,
            "lora_alpha": args.lora_alpha,
            "instruction_part": repr(QWEN_INSTRUCTION_PART),
            "response_part": repr(QWEN_RESPONSE_PART),
            "train_stats": train_stats,
            "leakage_report": leak_report,
            "checkpoint_dir": str(ckpt_dir),
            "output_dir": str(out_dir),
        }
        print(json.dumps(dry_summary, indent=2))
        return

    gpu_cfg = resolve_training_gpu_config(min_vram_gb=12.0)
    hf_token = resolve_hf_token(required=False)

    if gpu_cfg.fp16:
        # Prevent Unsloth BF16 stochastic rounding on Turing T4 (cc 7.5 lacks native BF16)
        os.environ["UNSLOTH_BF16_STOCHASTIC_ROUNDING"] = "0"

    # Lazy GPU-only imports: `unsloth` MUST be imported before `trl`/`transformers`/`peft`!
    from unsloth import FastVisionModel  # type: ignore[import-not-found]  # noqa: I001
    from unsloth.trainer import UnslothVisionDataCollator  # type: ignore[import-not-found]
    import torch
    from trl import SFTConfig, SFTTrainer  # type: ignore[import-not-found]

    load_dtype = torch.bfloat16 if gpu_cfg.bf16 else torch.float16
    model, tokenizer = FastVisionModel.from_pretrained(
        model_id,
        max_seq_length=args.max_seq_length,
        dtype=load_dtype,
        load_in_4bit=True,
        use_gradient_checkpointing="unsloth",
        token=hf_token,
    )
    lock_processor_pixel_bounds(tokenizer)
    model = FastVisionModel.get_peft_model(
        model,
        finetune_vision_layers=True,
        finetune_language_layers=True,
        finetune_attention_modules=True,
        finetune_mlp_modules=True,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0,
        bias="none",
        random_state=42,
        use_rslora=False,
        loftq_config=None,
    )
    FastVisionModel.for_training(model)
    dtype_cast_stats = ensure_amp_compatible_param_dtypes(model, fp16=gpu_cfg.fp16)
    if gpu_cfg.fp16:
        print(f"[T4 FP16 AMP Guard] {dtype_cast_stats}", flush=True)
    trainable_params = assert_has_trainable_parameters(model, context="Unsloth Vision SFT")

    train_dataset = LazyVisionSftDataset(sft_records)
    collator = UnslothVisionDataCollator(
        model,
        tokenizer,
        resize="max",
        max_seq_length=args.max_seq_length,
        train_on_responses_only=True,
        instruction_part=QWEN_INSTRUCTION_PART,
        response_part=QWEN_RESPONSE_PART,
        force_match=True,
    )
    first_batch = collator([train_dataset[0]])
    mask_stats = verify_assistant_only_loss_mask(
        first_batch,
        getattr(tokenizer, "tokenizer", tokenizer),
    )
    print(f"[SFT Loss Mask Verified] {mask_stats}", flush=True)

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    resume_ckpt = find_latest_checkpoint(ckpt_dir) if args.resume else None

    _, trainer_kwargs = build_sft_trainer_kwargs(
        SFTTrainer,
        SFTConfig,
        model=model,
        tokenizer=tokenizer,
        collator=collator,
        train_dataset=train_dataset,
        base_config_kwargs={
            "output_dir": str(ckpt_dir),
            "per_device_train_batch_size": args.batch_size,
            "gradient_accumulation_steps": args.grad_accum,
            "warmup_steps": 5 if args.mode == "smoke" else 15,
            "max_steps": eff_max_steps,
            "num_train_epochs": args.epochs,
            "learning_rate": args.lr,
            "fp16": gpu_cfg.fp16,
            "bf16": gpu_cfg.bf16,
            "logging_steps": 1 if args.mode == "smoke" else 5,
            "save_strategy": "steps",
            "save_steps": eff_save_steps,
            "save_total_limit": 3,
            "optim": "adamw_8bit",
            "max_grad_norm": 0.3,
            "weight_decay": 0.01,
            "lr_scheduler_type": "cosine",
            "seed": 42,
            "remove_unused_columns": False,
            "dataset_text_field": "",
            "dataset_kwargs": {"skip_prepare_dataset": True},
            "max_seq_length": args.max_seq_length,
            "report_to": "none",
        },
    )

    trainer = SFTTrainer(**trainer_kwargs)
    train_res = trainer.train(resume_from_checkpoint=resume_ckpt)

    model.save_pretrained(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))
    stamp_preprocessor_pixel_config(out_dir)

    merged_16bit_dir: str | None = None
    if args.save_merged_dir is not None:
        args.save_merged_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained_merged(
            str(args.save_merged_dir),
            tokenizer=tokenizer,
            save_method="merged_16bit",
        )
        sync_v4_compatible_configs(
            args.save_merged_dir,
            tok_repo,
            hf_token=hf_token,
        )
        merged_16bit_dir = str(args.save_merged_dir)

    raw_loss = getattr(train_res, "training_loss", None)
    clean_loss = (
        float(raw_loss)
        if isinstance(raw_loss, (int, float)) and math.isfinite(float(raw_loss))
        else None
    )
    summary_out = {
        "mode": args.mode,
        "model_size": args.model_size,
        "model_id": model_id,
        "gpu": gpu_cfg.model_dump(mode="json"),
        "trainable_parameters": trainable_params,
        "train_loss": clean_loss,
        "global_step": int(getattr(train_res, "global_step", 0) or 0),
        "mask_stats": mask_stats,
        "train_stats": train_stats,
        "leakage_report": leak_report,
        "resumed_from": resume_ckpt,
        "output_dir": str(out_dir),
        "save_merged_dir": merged_16bit_dir,
    }
    summary_path = out_dir / "sft_summary.json"
    summary_path.write_text(json.dumps(summary_out, indent=2), encoding="utf-8")
    print(json.dumps(summary_out, indent=2))

    if args.mlflow:
        mlflow, _ = setup_mlflow_experiment(
            repo_root=repo_root,
            experiment_name="findoc-vlm-phase3-sft",
        )
        with mlflow.start_run(run_name=f"sft-{args.model_size}-{args.mode}"):
            mlflow.log_params(
                {
                    "mode": args.mode,
                    "model_size": args.model_size,
                    "model_id": model_id,
                    "gpu": gpu_cfg.gpu_label,
                    "dtype": gpu_cfg.dtype,
                    "lora_r": args.lora_r,
                    "max_seq_length": args.max_seq_length,
                    "max_target_tokens": args.max_target_tokens,
                    "samples_kept": len(sft_records),
                }
            )
            if clean_loss is not None:
                mlflow.log_metric("train_loss", clean_loss)
            mlflow.log_metric("global_step", float(summary_out["global_step"]))
            mlflow.log_artifact(str(summary_path))


if __name__ == "__main__":
    main()
