"""LoRA merge + Vision-Safe FP8_DYNAMIC / AWQ quantization + HF Hub & MLflow Registry CLI."""

from __future__ import annotations

import argparse
import contextlib
import gc
import json
import shutil
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from src.contracts.constants import VLM_MAX_PIXELS, VLM_MIN_PIXELS
from src.training.common import (
    FP8_VISION_SAFE_IGNORE,
    QWEN25_VL_MODELS,
    ModelSize,
    QuantMethod,
    lock_processor_pixel_bounds,
    resolve_hf_token,
    resolve_training_gpu_config,
    setup_mlflow_experiment,
)
from src.training.train_sft import stamp_preprocessor_pixel_config

_REQUIRED_CONFIG_FILES: tuple[str, ...] = (
    "config.json",
    "preprocessor_config.json",
    "tokenizer_config.json",
    "tokenizer.json",
)
_OPTIONAL_PROCESSOR_FILES: tuple[str, ...] = (
    "chat_template.json",
    "chat_template.jinja",
    "special_tokens_map.json",
    "added_tokens.json",
    "vocab.json",
    "merges.txt",
    "video_preprocessor_config.json",
)


def resolve_effective_base_model(
    *,
    requested_base_model: str | None,
    adapter_dir: Path | None,
    model_size: str,
) -> str:
    """Resolve base model without accidentally discarding an SFT-merged local parent checkpoint."""
    if requested_base_model:
        return requested_base_model
    if adapter_dir is not None and (adapter_dir / "adapter_config.json").is_file():
        try:
            acfg = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
            recorded_base = str(acfg.get("base_model_name_or_path") or "").strip()
            # If the adapter was trained atop a local 16-bit merged SFT directory, preserve it!
            if recorded_base and Path(recorded_base).is_dir():
                return recorded_base
        except (OSError, ValueError):
            pass
    default_key: ModelSize = "3b" if model_size == "3b" else "7b"
    return QWEN25_VL_MODELS[default_key]


def _load_auto_processor(source: str, *, hf_token: str | None = None) -> Any:
    from transformers import AutoProcessor  # type: ignore[import-not-found]

    try:
        proc = AutoProcessor.from_pretrained(
            source,
            min_pixels=VLM_MIN_PIXELS,
            max_pixels=VLM_MAX_PIXELS,
            token=hf_token,
        )
    except ImportError:
        proc = AutoProcessor.from_pretrained(
            source,
            min_pixels=VLM_MIN_PIXELS,
            max_pixels=VLM_MAX_PIXELS,
            use_fast=False,
            token=hf_token,
        )
    lock_processor_pixel_bounds(proc)
    return proc


def register_mlflow_model_version(
    *,
    mlflow_mod: Any,
    run_id: str,
    artifact_uri: str,
    registered_name: str,
    alias: str = "Staging",
) -> str | None:
    """Register pointer model version in DagsHub/HTTP MLflow Registry and assign `Staging`."""
    from mlflow.tracking import MlflowClient

    client = MlflowClient()
    with contextlib.suppress(Exception):
        client.create_registered_model(registered_name)
    mv = client.create_model_version(
        name=registered_name,
        source=f"{artifact_uri.rstrip('/')}/model_manifest",
        run_id=run_id,
    )
    version_str = str(mv.version)
    try:
        client.set_registered_model_alias(registered_name, alias, version_str)
    except Exception:  # noqa: BLE001
        with contextlib.suppress(Exception):
            client.transition_model_version_stage(
                name=registered_name,
                version=version_str,
                stage=alias,
            )
    mlflow_mod.set_tag("registered_model_name", registered_name)
    mlflow_mod.set_tag("registered_model_version", version_str)
    mlflow_mod.set_tag("registry_stage", alias)
    return version_str


def build_fp8_quant_recipe_spec() -> dict[str, Any]:
    """Return canonical `FP8_DYNAMIC` recipe config preserving BF16 vision & merger layers."""
    return {
        "targets": "Linear",
        "scheme": "FP8_DYNAMIC",
        "ignore": list(FP8_VISION_SAFE_IGNORE),
    }


def build_awq_quant_recipe_spec() -> dict[str, Any]:
    """Return canonical `W4A16` AWQ recipe config preserving BF16 vision & merger layers."""
    return {
        "targets": "Linear",
        "scheme": "W4A16_ASYM",
        "ignore": list(FP8_VISION_SAFE_IGNORE),
    }


def ensure_processor_files(output_dir: Path, fallback_source_dir: Path | None) -> list[str]:
    """Copy any missing processor/tokenizer files from `fallback_source_dir` into `output_dir`."""
    if fallback_source_dir is None or not fallback_source_dir.is_dir():
        return []
    copied: list[str] = []
    for fname in _REQUIRED_CONFIG_FILES + _OPTIONAL_PROCESSOR_FILES:
        src = fallback_source_dir / fname
        dst = output_dir / fname
        if src.is_file() and not dst.exists():
            shutil.copy2(src, dst)
            copied.append(fname)
    return copied


def verify_quantized_export_dir(
    output_dir: Path, *, expect_quantized: bool = True
) -> dict[str, Any]:
    """Verify exported weights, `quantization_config`, processor, tokenizer & chat_template."""
    if not output_dir.is_dir():
        raise RuntimeError(f"Export directory does not exist: {output_dir}")

    missing: list[str] = []
    for fname in _REQUIRED_CONFIG_FILES:
        fpath = output_dir / fname
        if not fpath.is_file() or fpath.stat().st_size == 0:
            missing.append(fname)
    if missing:
        raise RuntimeError(
            f"Exported model directory '{output_dir}' is missing required files: {missing}. "
            "Refusing incomplete Hugging Face Hub push (would crash vLLM Qwen2.5-VL)."
        )

    safetensors = list(output_dir.glob("*.safetensors"))
    if not safetensors:
        raise RuntimeError(f"Exported directory '{output_dir}' contains no .safetensors files.")

    cfg = json.loads((output_dir / "config.json").read_text(encoding="utf-8"))
    if not isinstance(cfg, dict):
        raise RuntimeError(f"Invalid config.json in '{output_dir}'")
    if expect_quantized and "quantization_config" not in cfg:
        raise RuntimeError(
            f"Missing `quantization_config` in '{output_dir / 'config.json'}' "
            "after quantization export (`save_compressed=True`)."
        )

    prep = json.loads((output_dir / "preprocessor_config.json").read_text(encoding="utf-8"))
    if not isinstance(prep, dict) or not prep:
        raise RuntimeError(f"Empty or invalid preprocessor_config.json in '{output_dir}'")

    tok_cfg = json.loads((output_dir / "tokenizer_config.json").read_text(encoding="utf-8"))
    if not isinstance(tok_cfg, dict):
        raise RuntimeError(f"Invalid tokenizer_config.json in '{output_dir}'")

    # Ensure tokenizer.json parses cleanly
    tok_json = json.loads((output_dir / "tokenizer.json").read_text(encoding="utf-8"))
    if not isinstance(tok_json, dict) or not tok_json:
        raise RuntimeError(f"Invalid tokenizer.json in '{output_dir}'")

    has_chat_template = bool(tok_cfg.get("chat_template")) or any(
        (output_dir / ct_file).is_file() and (output_dir / ct_file).stat().st_size > 0
        for ct_file in ("chat_template.json", "chat_template.jinja")
    )
    if not has_chat_template:
        raise RuntimeError(
            f"Missing chat_template in '{output_dir}' (neither inside tokenizer_config.json "
            "nor as chat_template.json/chat_template.jinja)."
        )

    return {
        "output_dir": str(output_dir),
        "safetensors_count": len(safetensors),
        "has_quantization_config": "quantization_config" in cfg,
        "quant_method": (cfg.get("quantization_config") or {}).get("quant_method"),
        "image_processor_type": prep.get("image_processor_type"),
        "has_chat_template": has_chat_template,
    }


def main() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    load_dotenv(repo_root / ".env", override=False)

    parser = argparse.ArgumentParser(
        description="Merge LoRA weights, quantize Vision-Safe FP8/AWQ, verify & push to HF Hub."
    )
    parser.add_argument("--model-size", choices=["3b", "7b"], default="7b")
    parser.add_argument("--base-model", type=str, default=None)
    parser.add_argument("--adapter-dir", type=Path, default=None)
    parser.add_argument(
        "--merged-dir", type=Path, default=Path("/content/work/merged_findoc_model")
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("/content/work/quantized_findoc_model")
    )
    parser.add_argument("--quant-method", choices=["fp8", "awq", "none"], default="fp8")
    parser.add_argument(
        "--calib-manifest", type=Path, default=Path("data/processed/splits/train_manifest.json")
    )
    parser.add_argument("--calib-samples", type=int, default=64)
    parser.add_argument("--push-to-hub", type=str, default=None)
    parser.add_argument("--register-mlflow", action="store_true")
    parser.add_argument("--model-name", type=str, default="findoc-qwen2.5-vl")
    parser.add_argument("--cleanup-merged", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    base_model = resolve_effective_base_model(
        requested_base_model=args.base_model,
        adapter_dir=args.adapter_dir,
        model_size=args.model_size,
    )
    quant_method: QuantMethod = args.quant_method
    recipe_spec = (
        build_fp8_quant_recipe_spec()
        if quant_method == "fp8"
        else build_awq_quant_recipe_spec()
        if quant_method == "awq"
        else None
    )

    if args.dry_run:
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "base_model": base_model,
                    "adapter_dir": str(args.adapter_dir) if args.adapter_dir else None,
                    "merged_dir": str(args.merged_dir),
                    "output_dir": str(args.output_dir),
                    "quant_method": quant_method,
                    "recipe_spec": recipe_spec,
                    "vision_tower_ignored": list(FP8_VISION_SAFE_IGNORE),
                    "push_to_hub": args.push_to_hub,
                },
                indent=2,
            )
        )
        return

    gpu_cfg = resolve_training_gpu_config(
        requested_quant=quant_method,
        min_vram_gb=16.0,
    )
    hf_token = resolve_hf_token(required=bool(args.push_to_hub))

    merged_dir = args.merged_dir
    output_dir = args.output_dir
    has_premerged = (
        args.adapter_dir is None
        and merged_dir.is_dir()
        and any(merged_dir.glob("*.safetensors"))
    )
    if not has_premerged and (args.adapter_dir is None or not args.adapter_dir.exists()):
        raise FileNotFoundError(
            "Provide either an existing `--adapter-dir` to merge OR a pre-merged `--merged-dir` "
            f"containing .safetensors (got adapter_dir={args.adapter_dir}, merged_dir={merged_dir})"
        )

    import torch  # type: ignore[import-not-found]
    from peft import PeftModel  # type: ignore[import-not-found]
    from transformers import Qwen2_5_VLForConditionalGeneration

    merged_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    torch_dtype = torch.bfloat16 if gpu_cfg.bf16 else torch.float16

    if has_premerged:
        stamp_preprocessor_pixel_config(merged_dir)
        verify_quantized_export_dir(merged_dir, expect_quantized=False)
    else:
        assert args.adapter_dir is not None
        # Step 1: Merge LoRA into 16-bit base weights on fast /content/work/ SSD
        base = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            base_model,
            torch_dtype=torch_dtype,
            device_map="auto",
            token=hf_token,
        )
        peft_model = PeftModel.from_pretrained(base, str(args.adapter_dir), is_trainable=False)
        lora_layers = sum(
            1 for name, _ in peft_model.named_modules() if "lora_A" in name or "lora_B" in name
        )
        if lora_layers == 0:
            raise RuntimeError(
                f"Loaded 0 active LoRA layers from '{args.adapter_dir}' onto '{base_model}'. "
                "Refusing silent no-op merge."
            )
        merged_model = peft_model.merge_and_unload()
        processor = _load_auto_processor(base_model, hf_token=hf_token)

        merged_model.save_pretrained(str(merged_dir), safe_serialization=True)
        processor.save_pretrained(str(merged_dir))
        ensure_processor_files(
            merged_dir, Path(base_model) if Path(base_model).is_dir() else None
        )
        stamp_preprocessor_pixel_config(merged_dir)
        verify_quantized_export_dir(merged_dir, expect_quantized=False)

        # Release merge allocations completely before quantization pass
        del peft_model, base, merged_model
        gc.collect()
        torch.cuda.empty_cache()

    if quant_method == "none":
        if output_dir.resolve() != merged_dir.resolve():
            shutil.copytree(merged_dir, output_dir, dirs_exist_ok=True)
        stamp_preprocessor_pixel_config(output_dir)
        export_check = verify_quantized_export_dir(output_dir, expect_quantized=False)
    else:
        from llmcompressor import oneshot  # type: ignore[import-not-found]
        from llmcompressor.modifiers.quantization import (  # type: ignore[import-not-found]
            QuantizationModifier,
        )

        q_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            str(merged_dir),
            torch_dtype=torch_dtype,
        )
        q_processor = _load_auto_processor(str(merged_dir))

        if quant_method == "fp8":
            recipe: Any = QuantizationModifier(
                targets="Linear",
                scheme="FP8_DYNAMIC",
                ignore=list(FP8_VISION_SAFE_IGNORE),
            )
            oneshot(model=q_model, recipe=recipe)
        else:
            from datasets import Dataset  # type: ignore[import-untyped]
            from llmcompressor.modifiers.awq import AWQModifier  # type: ignore[import-not-found]

            from src.training.common import QwenTokenCounter, build_sft_records

            c_path = (
                args.calib_manifest
                if args.calib_manifest.is_absolute()
                else repo_root / args.calib_manifest
            )
            calib_recs, _ = build_sft_records(
                c_path,
                token_counter=QwenTokenCounter(tokenizer_source=str(merged_dir)),
                limit=args.calib_samples,
                repo_root=repo_root,
            )
            calib_texts = [
                q_processor.apply_chat_template(
                    [
                        {"role": "user", "content": [{"type": "text", "text": r["prompt"]}]},
                        {
                            "role": "assistant",
                            "content": [{"type": "text", "text": r["target_json"]}],
                        },
                    ],
                    tokenize=False,
                    add_generation_prompt=False,
                )
                for r in calib_recs
            ]
            tok_fn = getattr(q_processor, "tokenizer", q_processor)
            calib_ds = Dataset.from_dict({"text": calib_texts}).map(
                lambda ex: tok_fn(
                    ex["text"], padding=False, max_length=2048, truncation=True
                ),
                remove_columns=["text"],
            )
            recipe = [
                AWQModifier(ignore=list(FP8_VISION_SAFE_IGNORE)),
                QuantizationModifier(
                    targets="Linear",
                    scheme="W4A16_ASYM",
                    ignore=list(FP8_VISION_SAFE_IGNORE),
                ),
            ]
            oneshot(
                model=q_model,
                dataset=calib_ds,
                recipe=recipe,
                num_calibration_samples=len(calib_texts),
                max_seq_length=2048,
            )

        q_model.save_pretrained(str(output_dir), save_compressed=True)
        q_processor.save_pretrained(str(output_dir))
        ensure_processor_files(output_dir, merged_dir)
        stamp_preprocessor_pixel_config(output_dir)
        export_check = verify_quantized_export_dir(output_dir, expect_quantized=True)

        del q_model
        gc.collect()
        torch.cuda.empty_cache()

    if args.cleanup_merged and output_dir.resolve() != merged_dir.resolve() and merged_dir.is_dir():
        shutil.rmtree(merged_dir, ignore_errors=True)

    hub_url: str | None = None
    if args.push_to_hub:
        from huggingface_hub import HfApi

        api = HfApi(token=hf_token)
        api.create_repo(repo_id=args.push_to_hub, exist_ok=True, private=False)
        api.upload_folder(
            folder_path=str(output_dir),
            repo_id=args.push_to_hub,
            commit_message=f"Upload {args.model_name} ({quant_method}, vision-safe BF16 tower)",
        )
        hub_url = f"https://huggingface.co/{args.push_to_hub}"

    result = {
        "base_model": base_model,
        "adapter_dir": str(args.adapter_dir),
        "quant_method": quant_method,
        "recipe_spec": recipe_spec,
        "gpu": gpu_cfg.model_dump(mode="json"),
        "export_check": export_check,
        "hub_url": hub_url,
    }
    summary_path = output_dir / "quantize_summary.json"
    summary_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))

    if args.register_mlflow:
        mlflow, used_local = setup_mlflow_experiment(
            repo_root=repo_root,
            experiment_name="findoc-vlm-phase3-registry",
        )
        reg_name = f"{args.model_name}-{args.model_size}-{quant_method}"
        with mlflow.start_run(run_name=f"export-{reg_name}") as run:
            mlflow.log_params(
                {
                    "base_model": base_model,
                    "model_size": args.model_size,
                    "quant_method": quant_method,
                    "vision_ignored": ",".join(FP8_VISION_SAFE_IGNORE),
                    "hub_repo": args.push_to_hub or "local_only",
                    "gpu": gpu_cfg.gpu_label,
                }
            )
            mlflow.log_artifact(str(summary_path), artifact_path="model_manifest")
            if not used_local:
                ver = register_mlflow_model_version(
                    mlflow_mod=mlflow,
                    run_id=str(run.info.run_id),
                    artifact_uri=str(run.info.artifact_uri),
                    registered_name=reg_name,
                    alias="Staging",
                )
                print(
                    f"[MLflow Registry] Registered {reg_name} v{ver} (Staging) "
                    f"run_id={run.info.run_id}"
                )
            else:
                mlflow.set_tag("registry_stage", "Staging_LocalFileStoreFallback")
                mlflow.set_tag("registered_model_name", reg_name)
                print(f"[MLflow FileStore] Logged export run_id={run.info.run_id}")


if __name__ == "__main__":
    main()
