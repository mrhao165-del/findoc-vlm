# Phase 3: VLM Post-Training (SFT + DPO) & High-Throughput vLLM GPU Serving

## 1. Objective
Build the controlled Synthetic DPO pair mining pipeline, fine-tune `Qwen2.5-VL-3B-Instruct` (MVP) and `Qwen2.5-VL-7B-Instruct` (flagship) via **Unsloth QLoRA (SFT -> DPO)** on **Google Colab Pro**, log all experiments and register models in **DagsHub MLflow**, quantize to **AWQ/FP8** pushed to **Hugging Face Hub**, and serve via **vLLM** with `response_format={"type": "json_schema"}` to populate **Table 1** and **Table 2** (`localhost` concurrency 1 / 8 / 32).

## 2. Scope Boundary
- **IN SCOPE:**
  - `src/data/mine_dpo_pairs.py`: mines real failure modes from Base `Qwen2.5-VL` + verifies chosen JSON via ground truth & Gemini teacher (`--dry-run`, `--max-budget-usd`, `sha256` idempotent cache)
  - `src/training/train_sft.py`, `src/training/train_dpo.py`, `src/training/merge_and_quantize.py` (strictly importing `IMAGE_DPI`, `VLM_MIN_PIXELS`, `VLM_MAX_PIXELS`, T4 `float16` guard vs L4/A100 `bfloat16`/FP8, `/content/work/` scratch, `save_steps=50` checkpoints to Drive, DagsHub MLflow logging + Registry)
  - Thin Colab launchers: `notebooks/02_colab_train_sft_dpo.ipynb` and `notebooks/03_colab_vllm_serve_bench.ipynb`
  - Pure `localhost` vLLM serving concurrency benchmark (`benchmarks/bench_vllm.py` -> **Table 2**) and full extraction ablation (`benchmarks/eval_extraction.py` -> **Table 1**: Unconstrained JSON Validity % vs Constrained Field F1 / TEDS / Accounting Verified Rate / Cost per 1K pages)
- **OUT OF SCOPE:**
  - DO NOT modify Qdrant retrieval pipelines (Phase 2)
  - DO NOT wire FastAPI Gateway, Redis Semantic Cache, or `cloudflared` load testing yet (Phase 4)
  - DO NOT write Helm charts or Terraform (Phase 5)

## 3. Contracts & Dependencies
- Strictly enforce `IMAGE_DPI = 150`, `VLM_MIN_PIXELS = 200704`, `VLM_MAX_PIXELS = 1003520` (`docs/01-contracts.md#constants`) across training data preprocessing AND `vllm serve --mm-processor-kwargs '{"min_pixels": 200704, "max_pixels": 1003520}'`.
- Use OpenAI-standard `response_format={"type": "json_schema", "json_schema": ...}` (`docs/01-contracts.md#vllm-contract`).
- Isolate Colab dependencies in `envs/colab/requirements-unsloth.txt` and `envs/colab/requirements-vllm.txt` (NO Docker on Colab; unpack images to `/content/work/`).
- Follow strict **3B MVP first -> 7B flagship second** sequence to minimize Colab Pro Compute Unit burn.
- **CRITICAL BENCHMARK RULE:** Run `benchmarks/bench_vllm.py` (Table 2) strictly against `http://127.0.0.1:8000/v1` inside the same Colab L4 VM so tunnel/internet latency never contaminates vLLM TTFT/TPOT numbers.

## 4. Files to Create / Modify
- `benchmarks/eval_extraction.py` (Modify — **Step 0 Prerequisite:** normalize cross-platform POSIX `image_path` separators `\\` -> `/` so Windows manifests execute on Linux Colab + add bounded `--concurrency` for vLLM continuous batching 5–8x speedup)
- `src/data/prepare_corpus_a.py` (Modify — **Step 0 Prerequisite:** emit `.as_posix()` paths cleanly)
- `src/data/mine_dpo_pairs.py` (Create — mines Base VLM failures + verified chosen pairs strictly from `train_manifest.json`)
- `src/training/__init__.py` (Create)
- `src/training/common.py` (Create — GPU capability detector forcing `float16` on T4 vs `bfloat16` on L4/A100, image resize enforcing `VLM_MIN_PIXELS..VLM_MAX_PIXELS`, DagsHub MLflow logger)
- `src/training/train_sft.py` (Create — Unsloth `FastVisionModel` QLoRA SFT CLI with `--mode smoke|full`, `--model-size 3b|7b`, `--checkpoint-dir`, `--resume`)
- `src/training/train_dpo.py` (Create — Multimodal DPO CLI + `--mode smoke` 20-sample compatibility verifier)
- `src/training/merge_and_quantize.py` (Create — LoRA merge -> AWQ/FP8 quantization -> HF Hub push -> DagsHub MLflow Model Registry registration)
- `benchmarks/bench_vllm.py` (Create — Async OpenAI-client benchmark measuring TTFT p50/p95, TPOT, throughput tok/s, peak GPU VRAM at concurrency `1, 8, 32` -> **Table 2**)
- `notebooks/02_colab_train_sft_dpo.ipynb` (Create — Thin launcher <= 30 lines)
- `notebooks/03_colab_vllm_serve_bench.ipynb` (Create — Thin launcher starting `vllm serve`, running `localhost` Table 1 & Table 2 benchmarks, and optionally starting `cloudflared` tunnel for Phase 4)
- `tests/test_training_configs.py` (Create — local CPU unit tests verifying pixel constants, T4 dtype guardrail, DPO pair schema & zero test-set leakage, and MLflow/provenance serialization)

## 5. Implementation Steps
0. **Mandatory Pre-Colab Cross-Platform & Batching Patch (Table 1 Prerequisites):**
   - Patch `benchmarks/eval_extraction.py` to normalize `image_path` across Windows/Linux (`Path(str(rec["image_path"]).replace("\\", "/"))`) and add `--concurrency` for `--provider vllm` continuous batching (5–8x faster on L4, minimizing Compute Unit burn).
   - Patch `src/data/prepare_corpus_a.py` to serialize `image_path` via `.as_posix()`.
   - *(Note on Phase 1 Diagnostic Run: A 97-sample Colab L4 test previously verified `vllm serve` + XGrammar `json_schema` works on L4 without OOM: `0.0%` unconstrained raw JSON validity, `+0.1958` TEDS-Struct gain with constrained decoding (`0.4935 -> 0.6893`), and `69.6%` (`16/23`) accounting verified rate, motivating SFT+DPO. It was archived to `reports/smoke/phase1_baseline_vllm_97samples.{json,md}` because it ran on a 97-sample subset.)*
1. Implement `src/training/common.py` with unit-tested GPU capability guard (`cc < 8.0` -> `float16`, reject `FP8`/`BF16`) and shared pixel-bound preprocessing.
2. Implement `src/data/mine_dpo_pairs.py` asserting 100% of mined pairs come strictly from `train_manifest.json` (`set(dpo_groups) & set(test_groups) == set()`).
3. Implement `train_sft.py`, `train_dpo.py`, `merge_and_quantize.py`, `benchmarks/bench_vllm.py`, and thin Colab launchers `notebooks/02_*.ipynb` and `notebooks/03_*.ipynb`.
4. **Colab Smoke Validation (Cheap T4/L4, <= 10 min):** Run `train_sft.py --mode smoke --model-size 3b --max-steps 10` and `train_dpo.py --mode smoke --model-size 3b --limit 20 --max-steps 5` to verify end-to-end multimodal collator compatibility, Drive checkpoint resume, and DagsHub MLflow logging before committing full Compute Units.
5. **MVP 3B Full Run -> Flagship 7B Full Run (Colab L4 24GB):** Train SFT -> DPO, merge & quantize AWQ/FP8, push to Hugging Face Hub, register version in DagsHub MLflow (`Staging` alias).
6. **Consolidated Single-Session L4 Serve & Benchmark (`localhost:8000`):** Run `benchmarks/bench_vllm.py --mode full --concurrency 1,8,32` (**Table 2**) AND evaluate **ALL 5 local VLM variants** (`Base 3B`, `SFT+DPO 3B`, `Base 7B`, `SFT 7B`, `SFT+DPO 7B`) in a **single consolidated Colab L4 session** strictly against the locked **210-sample `data/processed/splits/test_manifest.json` (`SHA e103ec7e4d4460ee`)** with `--concurrency 8` (both `unconstrained` and `constrained`), ensuring 100% apples-to-apples **Table 1** parity with `gemini-3.5-flash-lite`.

## 6. Verification Gate
The Agent MUST run and paste verbatim outputs:
- Local CPU check: `pytest tests/test_training_configs.py -v` (100% pass, including T4 precision guard & zero train/test group overlap on DPO pairs)
- Local dry-run check: `python -m src.data.mine_dpo_pairs --mode smoke --limit 20 --dry-run` (prints estimated Gemini teacher cost and exits cleanly)
- Colab Pro Smoke Gate (pasted notebook output): `train_sft.py --mode smoke` (10 steps) + `train_dpo.py --mode smoke` (20 samples) complete without OOM or collator error, checkpoint appears on Drive, run appears in DagsHub MLflow.
- Phase 3 Full Sign-off (pasted Colab L4 output):
  - `reports/full/phase3_table1_extraction.md` populated with Base 3B/7B vs SFT vs SFT+DPO vs Gemini API (both Unconstrained JSON Validity % AND Constrained F1/TEDS/Accounting Verified Rate).
  - `reports/full/phase3_table2_vllm_serving.md` populated with `localhost` concurrency `1 / 8 / 32` TTFT/TPOT/throughput/VRAM metrics.
  - Quantized weights pushed to Hugging Face Hub and model registered in DagsHub MLflow.

## 7. Failure & Escalation Policy
- **Unsloth Vision DPO Collator Failure:** If `train_dpo.py --mode smoke` hits an `unsloth` + `trl` multimodal DPO incompatibility, DO NOT hack around it with text-only DPO or fake metrics. Stop, create `ADR/002-vision-alignment-strategy.md`, and pivot cleanly to either (a) standard `peft` + `trl` `DPOTrainer` (4-bit `bitsandbytes` on Colab L4/A100) or (b) **Rejection-Sampling Fine-Tuning (RFT)** training on `accounting_check == verified` trajectories mined from `train_manifest.json`.
- **vLLM `response_format.json_schema` Multimodal Bug:** If the pinned vLLM release rejects `response_format` with `Qwen2.5-VL` image inputs, verify exact vLLM version compatibility, test `extra_body={"guided_json": ...}` or upgrade pinned version in `envs/colab/requirements-vllm.txt`, and log an ADR before proceeding.
- **No Local GPU Fabrication:** Never run fake/CPU-mocked vLLM benchmarks on the local laptop to populate Table 2.
