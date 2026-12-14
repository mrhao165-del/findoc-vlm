"""Multimodal DPO alignment CLI (`unsloth` / `peft_trl` / `rft`) with zero-leakage barrier."""

from __future__ import annotations

import argparse
import importlib.util
import inspect
import json
import math
import os
from pathlib import Path
from typing import Any, Literal

from dotenv import load_dotenv

from src.contracts.accounting_verifier import AccountingCheckStatus, verify_accounting
from src.contracts.constants import VLM_MAX_PIXELS, VLM_MIN_PIXELS
from src.contracts.financial import FinancialExtraction
from src.data.mine_dpo_pairs import DpoPairRecord, assert_zero_test_leakage
from src.training.common import (
    QWEN25_VL_MODELS,
    QWEN_INSTRUCTION_PART,
    QWEN_RESPONSE_PART,
    UNSLOTH_QWEN25_VL_MODELS,
    QwenTokenCounter,
    TokenCounter,
    build_sft_records,
    find_latest_checkpoint,
    lock_processor_pixel_bounds,
    resolve_hf_token,
    resolve_image_path,
    resolve_training_gpu_config,
    setup_mlflow_experiment,
    stratified_limit_records,
)
from src.training.train_sft import (
    LazyVisionSftDataset,
    assert_has_trainable_parameters,
    build_sft_trainer_kwargs,
    ensure_amp_compatible_param_dtypes,
    stamp_preprocessor_pixel_config,
    verify_assistant_only_loss_mask,
)

DpoBackend = Literal["peft_trl", "unsloth", "rft"]
_DPO_DEFAULT_SEQ_LEN: dict[str, int] = {"3b": 4608, "7b": 4096}
_DPO_DEFAULT_TARGET_TOKENS: dict[str, int] = {"3b": 2800, "7b": 2400}
_LORA_LINEAR_MODULES: list[str] = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]


def build_dpo_preference_sample(pair: dict[str, Any], image: Any) -> dict[str, Any]:
    """Build TRL `DataCollatorForVisionPreference` sample matching `rlaif-v_formatted` schema."""
    return {
        "prompt": [
            {
                "role": "user",
                "content": [
                    {"type": "image", "text": None},
                    {"type": "text", "text": str(pair["prompt"])},
                ],
            }
        ],
        "chosen": [
            {
                "role": "assistant",
                "content": [{"type": "text", "text": str(pair["chosen_json"])}],
            }
        ],
        "rejected": [
            {
                "role": "assistant",
                "content": [{"type": "text", "text": str(pair["rejected_json"])}],
            }
        ],
        "images": [image],
    }


def build_dpo_config_kwargs(
    dpo_config_cls: Any,
    base_kwargs: dict[str, Any],
    *,
    enable_liger: bool = True,
    model_adapter_name: str | None = None,
    ref_adapter_name: str | None = None,
) -> dict[str, Any]:
    """Filter `DPOConfig` kwargs across `trl` versions and enable safe VRAM optimizations."""
    params = inspect.signature(dpo_config_cls.__init__).parameters
    out = {k: v for k, v in base_kwargs.items() if k in params}

    if "gradient_checkpointing" in params:
        out.setdefault("gradient_checkpointing", True)
    if "gradient_checkpointing_kwargs" in params:
        out.setdefault("gradient_checkpointing_kwargs", {"use_reentrant": False})
    if (
        enable_liger
        and "use_liger_kernel" in params
        and importlib.util.find_spec("liger_kernel") is not None
    ):
        out.setdefault("use_liger_kernel", True)
    if model_adapter_name and "model_adapter_name" in params:
        out["model_adapter_name"] = model_adapter_name
    if ref_adapter_name and "ref_adapter_name" in params:
        out["ref_adapter_name"] = ref_adapter_name
    return out


def load_and_filter_dpo_pairs(
    pairs_path: Path,
    *,
    token_counter: TokenCounter,
    test_manifest_path: Path,
    val_manifest_path: Path | None = None,
    max_target_tokens: int = 2800,
    max_seq_length: int = 4608,
    limit: int | None = None,
    repo_root: Path | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Validate DPO JSONL, enforce zero test leakage, verify accounting, and filter by tokens."""
    if not pairs_path.exists():
        raise FileNotFoundError(
            f"DPO pairs file not found: {pairs_path}. "
            "Run `python -m src.data.mine_dpo_pairs` first."
        )

    raw_items: list[dict[str, Any]] = []
    for line in pairs_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = DpoPairRecord.model_validate_json(line)
        raw_items.append(rec.model_dump(mode="json"))

    leakage_report = assert_zero_test_leakage(
        raw_items,
        test_manifest_path=test_manifest_path,
        val_manifest_path=val_manifest_path,
    )

    eligible: list[dict[str, Any]] = []
    skipped_chosen_mismatch = 0
    skipped_over_tokens = 0
    for item in raw_items:
        chosen_ext = FinancialExtraction.model_validate_json(item["chosen_json"])
        chosen_acc = verify_accounting(chosen_ext)
        if chosen_acc.status == AccountingCheckStatus.MISMATCH:
            skipped_chosen_mismatch += 1
            continue

        img_path = resolve_image_path(item["image_path"], repo_root=repo_root)
        chosen_toks = token_counter.estimate_sample_tokens(
            img_path, item["prompt"], item["chosen_json"]
        )
        rej_toks = token_counter.estimate_sample_tokens(
            img_path, item["prompt"], item["rejected_json"]
        )
        max_tgt = max(chosen_toks["target_tokens"], rej_toks["target_tokens"])
        max_tot = max(chosen_toks["total_tokens"], rej_toks["total_tokens"])
        if max_tgt > max_target_tokens or max_tot > max_seq_length:
            skipped_over_tokens += 1
            continue

        eligible.append(
            {
                **item,
                "statement_type": chosen_ext.statement_type.value,
                "resolved_image_path": str(img_path),
                "chosen_accounting_status": chosen_acc.status.value,
                "max_pair_target_tokens": max_tgt,
                "max_pair_total_tokens": max_tot,
            }
        )

    kept = stratified_limit_records(eligible, limit, key_field="statement_type")
    stats = {
        "pairs_file": str(pairs_path),
        "raw_pairs": len(raw_items),
        "eligible_pairs": len(eligible),
        "kept_pairs": len(kept),
        "skipped_chosen_mismatch": skipped_chosen_mismatch,
        "skipped_over_tokens": skipped_over_tokens,
        "max_target_tokens": max_target_tokens,
        "max_seq_length": max_seq_length,
        "leakage_report": leakage_report,
    }
    return kept, stats


def main() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    load_dotenv(repo_root / ".env", override=False)

    parser = argparse.ArgumentParser(description="Multimodal DPO / RFT Alignment CLI.")
    parser.add_argument("--mode", choices=["smoke", "full"], default="smoke")
    parser.add_argument("--model-size", choices=["3b", "7b"], default="3b")
    parser.add_argument("--base-model", type=str, default=None)
    parser.add_argument("--sft-adapter", type=Path, default=None)
    parser.add_argument("--pairs-file", type=Path, default=None)
    parser.add_argument(
        "--train-manifest", type=Path, default=Path("data/processed/splits/train_manifest.json")
    )
    parser.add_argument(
        "--val-manifest", type=Path, default=Path("data/processed/splits/val_manifest.json")
    )
    parser.add_argument(
        "--test-manifest", type=Path, default=Path("data/processed/splits/test_manifest.json")
    )
    parser.add_argument(
        "--backend", choices=["peft_trl", "unsloth", "rft"], default="peft_trl"
    )
    parser.add_argument("--checkpoint-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--save-steps", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=5e-6)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--max-seq-length", type=int, default=None)
    parser.add_argument("--max-target-tokens", type=int, default=None)
    parser.add_argument("--no-liger", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--mlflow", action="store_true")
    args = parser.parse_args()

    eff_max_seq = (
        args.max_seq_length
        if args.max_seq_length is not None
        else _DPO_DEFAULT_SEQ_LEN[args.model_size]
    )
    eff_max_tgt = (
        args.max_target_tokens
        if args.max_target_tokens is not None
        else _DPO_DEFAULT_TARGET_TOKENS[args.model_size]
    )

    pairs_path = args.pairs_file or (repo_root / f"data/processed/dpo_pairs_{args.mode}.jsonl")
    if not pairs_path.is_absolute():
        pairs_path = repo_root / pairs_path
    train_path = (
        args.train_manifest
        if args.train_manifest.is_absolute()
        else repo_root / args.train_manifest
    )
    val_path = (
        args.val_manifest if args.val_manifest.is_absolute() else repo_root / args.val_manifest
    )
    test_path = (
        args.test_manifest if args.test_manifest.is_absolute() else repo_root / args.test_manifest
    )
    out_dir = args.output_dir or (
        repo_root / "outputs" / f"dpo_{args.model_size}_{args.mode}"
    )
    ckpt_dir = args.checkpoint_dir or (out_dir / "checkpoints")

    eff_limit = args.limit if args.limit is not None else (20 if args.mode == "smoke" else None)
    eff_max_steps = args.max_steps if args.max_steps is not None else (
        5 if args.mode == "smoke" else -1
    )
    eff_save_steps = args.save_steps if args.save_steps is not None else (
        5 if args.mode == "smoke" else 50
    )

    tok_repo = QWEN25_VL_MODELS[args.model_size]
    counter = QwenTokenCounter(tokenizer_source=tok_repo)

    if args.dry_run and not pairs_path.exists():
        cands, filter_stats = build_sft_records(
            train_path,
            token_counter=counter,
            max_target_tokens=eff_max_tgt,
            max_seq_length=eff_max_seq,
            exclude_gt_mismatch=True,
            limit=eff_limit,
            repo_root=repo_root,
        )
        leak_report = assert_zero_test_leakage(
            cands,
            test_manifest_path=test_path,
            val_manifest_path=val_path,
        )
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "pairs_file_exists": False,
                    "pairs_file": str(pairs_path),
                    "note": "Run `python -m src.data.mine_dpo_pairs` on Colab before training.",
                    "mode": args.mode,
                    "model_size": args.model_size,
                    "backend": args.backend,
                    "max_steps": eff_max_steps,
                    "max_seq_length": eff_max_seq,
                    "max_target_tokens": eff_max_tgt,
                    "eligible_train_records": len(cands),
                    "filter_stats": filter_stats,
                    "leakage_report": leak_report,
                },
                indent=2,
            )
        )
        return

    pairs, pair_stats = load_and_filter_dpo_pairs(
        pairs_path,
        token_counter=counter,
        test_manifest_path=test_path,
        val_manifest_path=val_path,
        max_target_tokens=eff_max_tgt,
        max_seq_length=eff_max_seq,
        limit=eff_limit,
        repo_root=repo_root,
    )
    if not pairs:
        raise RuntimeError(
            f"Zero DPO pairs remained after token/accounting filter in {pairs_path}."
        )

    if args.dry_run:
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "pairs_file_exists": True,
                    "mode": args.mode,
                    "model_size": args.model_size,
                    "backend": args.backend,
                    "base_model": args.base_model,
                    "sft_adapter": str(args.sft_adapter) if args.sft_adapter else None,
                    "max_steps": eff_max_steps,
                    "max_seq_length": eff_max_seq,
                    "max_target_tokens": eff_max_tgt,
                    "pair_stats": pair_stats,
                },
                indent=2,
            )
        )
        return

    gpu_cfg = resolve_training_gpu_config(min_vram_gb=12.0)
    hf_token = resolve_hf_token(required=False)
    model_source = (
        str(args.sft_adapter)
        if args.sft_adapter is not None
        else (
            args.base_model
            or (
                QWEN25_VL_MODELS[args.model_size]
                if args.backend == "peft_trl"
                else UNSLOTH_QWEN25_VL_MODELS[args.model_size]
            )
        )
    )
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    resume_ckpt = find_latest_checkpoint(ckpt_dir) if args.resume else None

    if args.backend == "rft":
        verified_rows = [
            p for p in pairs if p.get("chosen_accounting_status") == "verified"
        ] or pairs
        rft_records = [
            {
                "resolved_image_path": p["resolved_image_path"],
                "prompt": p["prompt"],
                "target_json": p["chosen_json"],
            }
            for p in verified_rows
        ]
        rft_ds = LazyVisionSftDataset(rft_records)

        if gpu_cfg.fp16:
            os.environ["UNSLOTH_BF16_STOCHASTIC_ROUNDING"] = "0"

        from unsloth import FastVisionModel  # type: ignore[import-not-found]  # noqa: I001
        from unsloth.trainer import UnslothVisionDataCollator  # type: ignore[import-not-found]
        import torch  # type: ignore[import-not-found]
        from trl import SFTConfig, SFTTrainer  # type: ignore[import-not-found]

        rft_base = args.base_model or UNSLOTH_QWEN25_VL_MODELS[args.model_size]
        load_dtype = torch.bfloat16 if gpu_cfg.bf16 else torch.float16
        model, tokenizer = FastVisionModel.from_pretrained(
            str(args.sft_adapter) if args.sft_adapter is not None else rft_base,
            max_seq_length=eff_max_seq,
            dtype=load_dtype,
            load_in_4bit=True,
            use_gradient_checkpointing="unsloth",
            token=hf_token,
        )
        lock_processor_pixel_bounds(tokenizer)
        if args.sft_adapter is None:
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
            )
        else:
            for name, param in model.named_parameters():
                if "lora_" in name:
                    param.requires_grad = True
        FastVisionModel.for_training(model)
        ensure_amp_compatible_param_dtypes(model, fp16=gpu_cfg.fp16)
        trainable_params = assert_has_trainable_parameters(model, context="Unsloth Vision RFT")
        collator = UnslothVisionDataCollator(
            model,
            tokenizer,
            resize="max",
            max_seq_length=eff_max_seq,
            train_on_responses_only=True,
            instruction_part=QWEN_INSTRUCTION_PART,
            response_part=QWEN_RESPONSE_PART,
            force_match=True,
        )
        mask_stats = verify_assistant_only_loss_mask(
            collator([rft_ds[0]]), getattr(tokenizer, "tokenizer", tokenizer)
        )
        _, rft_trainer_kwargs = build_sft_trainer_kwargs(
            SFTTrainer,
            SFTConfig,
            model=model,
            tokenizer=tokenizer,
            collator=collator,
            train_dataset=rft_ds,
            base_config_kwargs={
                "output_dir": str(ckpt_dir),
                "per_device_train_batch_size": args.batch_size,
                "gradient_accumulation_steps": args.grad_accum,
                "max_steps": eff_max_steps,
                "num_train_epochs": args.epochs,
                "learning_rate": args.lr,
                "fp16": gpu_cfg.fp16,
                "bf16": gpu_cfg.bf16,
                "save_strategy": "steps",
                "save_steps": eff_save_steps,
                "save_total_limit": 3,
                "optim": "adamw_8bit",
                "max_grad_norm": 0.3,
                "seed": 42,
                "remove_unused_columns": False,
                "dataset_text_field": "",
                "dataset_kwargs": {"skip_prepare_dataset": True},
                "max_seq_length": eff_max_seq,
                "report_to": "none",
            },
        )
        trainer = SFTTrainer(**rft_trainer_kwargs)
        train_res = trainer.train(resume_from_checkpoint=resume_ckpt)
        extra_meta: dict[str, Any] = {
            "rft_mask_stats": mask_stats,
            "trainable_parameters": trainable_params,
        }
        active_save_adapter: str | None = None
    else:
        from datasets import Dataset, Sequence  # type: ignore[import-untyped]
        from datasets import Image as HFImage

        pref_rows = [
            build_dpo_preference_sample(p, str(p["resolved_image_path"])) for p in pairs
        ]
        dpo_ds = Dataset.from_dict(
            {
                "prompt": [r["prompt"] for r in pref_rows],
                "chosen": [r["chosen"] for r in pref_rows],
                "rejected": [r["rejected"] for r in pref_rows],
                "images": [r["images"] for r in pref_rows],
            }
        ).cast_column("images", Sequence(HFImage()))

        model_adapter_name: str | None = None
        ref_adapter_name: str | None = None
        active_save_adapter = None

        if args.backend == "unsloth":
            if gpu_cfg.fp16:
                os.environ["UNSLOTH_BF16_STOCHASTIC_ROUNDING"] = "0"
            from unsloth import FastVisionModel  # noqa: I001
            import torch
            from trl import DPOConfig, DPOTrainer

            # Do NOT call text-only `PatchDPOTrainer()` on Qwen2.5-VL; it breaks `image_grid_thw`
            load_dtype = torch.bfloat16 if gpu_cfg.bf16 else torch.float16
            model, processor = FastVisionModel.from_pretrained(
                model_source,
                max_seq_length=eff_max_seq,
                dtype=load_dtype,
                load_in_4bit=True,
                use_gradient_checkpointing="unsloth",
                token=hf_token,
            )
            lock_processor_pixel_bounds(processor)
            if args.sft_adapter is None:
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
                )
            else:
                for name, param in model.named_parameters():
                    if "lora_" in name:
                        param.requires_grad = True
            FastVisionModel.for_training(model)
            ensure_amp_compatible_param_dtypes(model, fp16=gpu_cfg.fp16)
            trainable_params = assert_has_trainable_parameters(
                model, context="Unsloth Vision DPO"
            )
        else:
            import torch
            from peft import (  # type: ignore[import-not-found]
                LoraConfig,
                PeftModel,
                get_peft_model,
                prepare_model_for_kbit_training,
            )
            from transformers import (  # type: ignore[import-not-found]
                AutoProcessor,
                BitsAndBytesConfig,
                Qwen2_5_VLForConditionalGeneration,
            )
            from trl import DPOConfig, DPOTrainer

            base_id = args.base_model or tok_repo
            compute_dtype = torch.bfloat16 if gpu_cfg.bf16 else torch.float16
            bnb_cfg = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=compute_dtype,
            )
            base_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                base_id,
                torch_dtype=compute_dtype,
                quantization_config=bnb_cfg,
                attn_implementation="sdpa",
                device_map="auto",
                token=hf_token,
            )
            base_model = prepare_model_for_kbit_training(
                base_model,
                use_gradient_checkpointing=True,
                gradient_checkpointing_kwargs={"use_reentrant": False},
            )
            processor = AutoProcessor.from_pretrained(
                base_id,
                min_pixels=VLM_MIN_PIXELS,
                max_pixels=VLM_MAX_PIXELS,
                token=hf_token,
            )
            lock_processor_pixel_bounds(processor)

            if args.sft_adapter is not None:
                # Dual-adapter zero-extra-VRAM reference policy: pi_ref == pi_SFT (NOT pi_Base!)
                dpo_cfg_params = inspect.signature(DPOConfig.__init__).parameters
                if (
                    "model_adapter_name" in dpo_cfg_params
                    and "ref_adapter_name" in dpo_cfg_params
                ):
                    model = PeftModel.from_pretrained(
                        base_model,
                        str(args.sft_adapter),
                        adapter_name="policy",
                        is_trainable=True,
                    )
                    model.load_adapter(
                        str(args.sft_adapter),
                        adapter_name="sft_ref",
                        is_trainable=False,
                    )
                    model.set_adapter("policy")
                    model_adapter_name = "policy"
                    ref_adapter_name = "sft_ref"
                    active_save_adapter = "policy"
                else:
                    model = PeftModel.from_pretrained(
                        base_model, str(args.sft_adapter), is_trainable=True
                    )
            else:
                # When `--base-model` is `/content/work/sft_*_merged`, `ref_model=None` == `pi_SFT`!
                lora_cfg = LoraConfig(
                    r=args.lora_r,
                    lora_alpha=args.lora_alpha,
                    lora_dropout=0.0,
                    target_modules=list(_LORA_LINEAR_MODULES),
                    bias="none",
                    task_type="CAUSAL_LM",
                )
                model = get_peft_model(base_model, lora_cfg)
            ensure_amp_compatible_param_dtypes(model, fp16=gpu_cfg.fp16)
            trainable_params = assert_has_trainable_parameters(
                model, context="PEFT+TRL Vision DPO"
            )

        dpo_cfg_kwargs = build_dpo_config_kwargs(
            DPOConfig,
            {
                "output_dir": str(ckpt_dir),
                "per_device_train_batch_size": args.batch_size,
                "gradient_accumulation_steps": args.grad_accum,
                "warmup_steps": 2 if args.mode == "smoke" else 10,
                "max_steps": eff_max_steps,
                "num_train_epochs": args.epochs,
                "learning_rate": args.lr,
                "beta": args.beta,
                "fp16": gpu_cfg.fp16,
                "bf16": gpu_cfg.bf16,
                "logging_steps": 1 if args.mode == "smoke" else 5,
                "save_strategy": "steps",
                "save_steps": eff_save_steps,
                "save_total_limit": 3,
                "optim": "adamw_8bit",
                "max_grad_norm": 0.3,
                "seed": 42,
                "max_length": eff_max_seq,
                "dataset_num_proc": 1,
                "remove_unused_columns": False,
                "report_to": "none",
            },
            enable_liger=(not args.no_liger and gpu_cfg.bf16),
            model_adapter_name=model_adapter_name,
            ref_adapter_name=ref_adapter_name,
        )
        dpo_args = DPOConfig(**dpo_cfg_kwargs)
        dpo_tr_params = inspect.signature(DPOTrainer.__init__).parameters
        dpo_tr_kwargs: dict[str, Any] = {
            "model": model,
            "ref_model": None,
            "args": dpo_args,
            "train_dataset": dpo_ds,
        }
        if "processing_class" in dpo_tr_params:
            dpo_tr_kwargs["processing_class"] = processor
        else:
            dpo_tr_kwargs["tokenizer"] = processor

        dpo_trainer = DPOTrainer(**dpo_tr_kwargs)
        train_res = dpo_trainer.train(resume_from_checkpoint=resume_ckpt)
        tokenizer = processor
        extra_meta = {
            "trainable_parameters": trainable_params,
            "reference_policy": (
                "dual_adapter_sft_ref"
                if ref_adapter_name is not None
                else ("merged_sft_base" if args.base_model else "base_model")
            ),
            "use_liger_kernel": bool(dpo_cfg_kwargs.get("use_liger_kernel", False)),
        }

    if active_save_adapter is not None:
        # Save active policy adapter directly into `out_dir` root (not nested `out_dir/policy/`)
        if hasattr(model, "delete_adapter") and "sft_ref" in getattr(model, "peft_config", {}):
            model.set_adapter(active_save_adapter)
            model.delete_adapter("sft_ref")
        model.save_pretrained(str(out_dir))
        sub_adapter = out_dir / active_save_adapter
        if sub_adapter.is_dir() and not (out_dir / "adapter_config.json").is_file():
            for child in sub_adapter.iterdir():
                child.replace(out_dir / child.name)
            sub_adapter.rmdir()
    else:
        model.save_pretrained(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))
    stamp_preprocessor_pixel_config(out_dir)

    raw_dpo_loss = getattr(train_res, "training_loss", None)
    clean_dpo_loss = (
        float(raw_dpo_loss)
        if isinstance(raw_dpo_loss, (int, float)) and math.isfinite(float(raw_dpo_loss))
        else None
    )
    summary_out = {
        "mode": args.mode,
        "model_size": args.model_size,
        "backend": args.backend,
        "model_source": model_source,
        "gpu": gpu_cfg.model_dump(mode="json"),
        "train_loss": clean_dpo_loss,
        "global_step": int(getattr(train_res, "global_step", 0) or 0),
        "pair_stats": pair_stats,
        "resumed_from": resume_ckpt,
        "output_dir": str(out_dir),
        **extra_meta,
    }
    summary_path = out_dir / "dpo_summary.json"
    summary_path.write_text(json.dumps(summary_out, indent=2), encoding="utf-8")
    print(json.dumps(summary_out, indent=2))

    if args.mlflow:
        mlflow, _ = setup_mlflow_experiment(
            repo_root=repo_root,
            experiment_name="findoc-vlm-phase3-dpo",
        )
        with mlflow.start_run(run_name=f"dpo-{args.model_size}-{args.backend}-{args.mode}"):
            mlflow.log_params(
                {
                    "mode": args.mode,
                    "model_size": args.model_size,
                    "backend": args.backend,
                    "beta": args.beta,
                    "gpu": gpu_cfg.gpu_label,
                    "pairs_kept": len(pairs),
                }
            )
            if clean_dpo_loss is not None:
                mlflow.log_metric("train_loss", clean_dpo_loss)
            mlflow.log_metric("global_step", float(summary_out["global_step"]))
            mlflow.log_artifact(str(summary_path))


if __name__ == "__main__":
    main()
