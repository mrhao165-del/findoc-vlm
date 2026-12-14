"""Table 2 CLI: Pure `localhost:8000` vLLM Concurrency Benchmark (TTFT, TPOT, tok/s, VRAM)."""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import os
import statistics
import subprocess
import threading
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx
from dotenv import load_dotenv
from PIL import Image

from benchmarks.eval_extraction import EXTRACTION_PROMPT, _clamp_vllm_max_tokens
from src.contracts.constants import (
    IMAGE_DPI,
    VLLM_DEFAULT_PORT,
    VLM_MAX_PIXELS,
    VLM_MIN_PIXELS,
)
from src.contracts.financial import FinancialExtraction, vllm_response_format
from src.contracts.provenance import (
    BenchmarkReport,
    build_provenance,
    detect_runtime_gpu_label,
    resolve_mlflow_tracking_uri,
)
from src.training.common import resolve_image_path, stratified_limit_records

_LOCAL_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


def build_vllm_serve_cmd(
    model: str,
    *,
    host: str = "127.0.0.1",
    port: int = VLLM_DEFAULT_PORT,
    max_model_len: int = 8192,
    max_num_seqs: int = 32,
    gpu_memory_utilization: float = 0.90,
    quantization: str | None = None,
) -> list[str]:
    """Build `vllm serve` CLI enforcing pixel parity, L4 KV limits & `max_num_seqs=32`."""
    mm_kwargs = json.dumps(
        {"min_pixels": VLM_MIN_PIXELS, "max_pixels": VLM_MAX_PIXELS},
        separators=(",", ":"),
    )
    limit_mm = json.dumps({"image": 1}, separators=(",", ":"))
    cmd = [
        "vllm",
        "serve",
        model,
        "--host",
        host,
        "--port",
        str(port),
        "--max-model-len",
        str(max_model_len),
        "--max-num-seqs",
        str(max_num_seqs),
        "--gpu-memory-utilization",
        f"{gpu_memory_utilization:.2f}",
        "--mm-processor-kwargs",
        mm_kwargs,
        "--limit-mm-per-prompt",
        limit_mm,
    ]
    if quantization:
        cmd.extend(["--quantization", quantization])
    return cmd


def validate_localhost_url(base_url: str, *, allow_remote: bool = False) -> str:
    """Enforce localhost URL so Cloudflare/internet RTT never contaminates Table 2 latency."""
    cleaned = base_url.strip().rstrip("/")
    parsed = urlparse(cleaned)
    host = (parsed.hostname or "").lower()
    if parsed.scheme not in ("http", "https") or not host:
        raise ValueError(f"Invalid vLLM base URL: '{base_url}'")
    if not allow_remote and host not in _LOCAL_HOSTS:
        raise ValueError(
            f"Refusing non-localhost URL '{base_url}' for Table 2 benchmark "
            "(internet/tunnel jitter contaminates TTFT/TPOT). "
            "Use http://127.0.0.1:8000/v1 or pass --allow-remote-diagnostic explicitly."
        )
    return cleaned


def parse_sse_chunk_line(line: str) -> tuple[str, int | None]:
    """Parse one SSE `data: ...` line -> `(content_delta, completion_tokens_or_none)`."""
    s = line.strip()
    if not s or s.startswith(":") or not s.startswith("data:"):
        return "", None
    payload_str = s[5:].strip()
    if not payload_str or payload_str == "[DONE]":
        return "", None
    try:
        obj = json.loads(payload_str)
    except json.JSONDecodeError:
        return "", None

    delta_text = ""
    choices = obj.get("choices")
    if isinstance(choices, list) and choices:
        delta = choices[0].get("delta") or {}
        content = delta.get("content")
        if isinstance(content, str):
            delta_text = content

    comp_tokens: int | None = None
    usage = obj.get("usage")
    if isinstance(usage, dict) and usage.get("completion_tokens") is not None:
        comp_tokens = int(usage["completion_tokens"])
    return delta_text, comp_tokens


def parse_nvidia_smi_mem_mib(raw_output: str) -> float | None:
    """Parse max `memory.used` (MiB) from `nvidia-smi --query-gpu=memory.used` output."""
    vals: list[float] = []
    for line in raw_output.splitlines():
        tok = line.strip().split(",")[0].replace("MiB", "").strip()
        if not tok:
            continue
        try:
            vals.append(float(tok))
        except ValueError:
            continue
    return max(vals) if vals else None


class NvidiaSmiVramMonitor:
    """Background GPU memory poller measuring peak VRAM across separate `vllm serve` process."""

    def __init__(self, interval_s: float = 0.25) -> None:
        self.interval_s = interval_s
        self.peak_mib: float | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _sample_once(self) -> None:
        try:
            proc = subprocess.run(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
                timeout=2,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout:
                mib = parse_nvidia_smi_mem_mib(proc.stdout)
                if mib is not None and (self.peak_mib is None or mib > self.peak_mib):
                    self.peak_mib = mib
        except (OSError, subprocess.SubprocessError):
            pass

    def _loop(self) -> None:
        while not self._stop.is_set():
            self._sample_once()
            self._stop.wait(self.interval_s)

    def __enter__(self) -> NvidiaSmiVramMonitor:
        self._sample_once()
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *_args: object) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self._sample_once()

    @property
    def peak_gib(self) -> float | None:
        return round(self.peak_mib / 1024.0, 3) if self.peak_mib is not None else None


def _percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, max(0, int(round((pct / 100.0) * (len(s) - 1)))))
    return float(s[idx])


def _prepare_encoded_payloads(
    manifest_path: Path,
    *,
    max_images: int,
    max_tokens: int,
    model: str,
    max_model_len: int = 8192,
    repo_root: Path | None = None,
) -> tuple[list[dict[str, Any]], str]:
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")
    obj = json.loads(manifest_path.read_text(encoding="utf-8"))
    dvc_hash = str(obj.get("manifest_sha256") or "")

    # Prefer labeled records (`VietFinTab` + `cord-v2`) guaranteed present in Colab archive,
    # stratified across statement types so Table 2 tests dense Vietnamese tables & invoices.
    all_with_img = [r for r in obj.get("records", []) if r.get("image_path")]
    labeled_with_img: list[dict[str, Any]] = []
    for r in all_with_img:
        gt = r.get("gt_extraction")
        if not isinstance(gt, dict):
            continue
        p = resolve_image_path(r["image_path"], repo_root=repo_root)
        if p.exists():
            labeled_with_img.append(
                {
                    **r,
                    "_resolved_path": p,
                    "statement_type": str(gt.get("statement_type") or "other"),
                }
            )

    if labeled_with_img:
        chosen_recs = stratified_limit_records(
            labeled_with_img, max_images, key_field="statement_type"
        )
    else:
        fallback_recs: list[dict[str, Any]] = []
        for r in all_with_img:
            p = resolve_image_path(r["image_path"], repo_root=repo_root)
            if p.exists():
                fallback_recs.append({**r, "_resolved_path": p})
        chosen_recs = stratified_limit_records(fallback_recs, max_images, key_field="source")

    if not chosen_recs:
        raise FileNotFoundError(
            f"No existing benchmark images found on disk for manifest {manifest_path}."
        )

    resp_fmt = vllm_response_format(FinancialExtraction)
    payloads: list[dict[str, Any]] = []
    for rec in chosen_recs:
        img_path = Path(rec["_resolved_path"])
        with Image.open(img_path) as im:
            w, h = int(im.width), int(im.height)
            px = w * h
            if px > VLM_MAX_PIXELS:
                raise ValueError(f"{img_path} pixels={px} > VLM_MAX_PIXELS={VLM_MAX_PIXELS}")
        eff_max_tok = _clamp_vllm_max_tokens(
            max_tokens, img_width=w, img_height=h, max_model_len=max_model_len
        )
        b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")
        mime = "image/png" if img_path.suffix.lower() == ".png" else "image/jpeg"
        payloads.append(
            {
                "model": model,
                "temperature": 0.0,
                "max_tokens": eff_max_tok,
                "stream": True,
                "stream_options": {"include_usage": True},
                "response_format": resp_fmt,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:{mime};base64,{b64}"},
                            },
                            {"type": "text", "text": EXTRACTION_PROMPT},
                        ],
                    }
                ],
            }
        )
    return payloads, dvc_hash


async def _stream_single_request(
    client: httpx.AsyncClient,
    *,
    endpoint: str,
    headers: dict[str, str],
    payload: dict[str, Any],
) -> dict[str, float]:
    t0 = time.perf_counter()
    first_tok_t: float | None = None
    last_tok_t: float | None = None
    comp_tokens = 0
    chunk_count = 0

    async with client.stream("POST", endpoint, json=payload, headers=headers) as resp:
        resp.raise_for_status()
        async for line in resp.aiter_lines():
            delta, usage_comp = parse_sse_chunk_line(line)
            if delta:
                now = time.perf_counter()
                if first_tok_t is None:
                    first_tok_t = now
                last_tok_t = now
                chunk_count += 1
            if usage_comp is not None and usage_comp > 0:
                comp_tokens = usage_comp

    t_end = time.perf_counter()
    if first_tok_t is None:
        first_tok_t = t_end
    if last_tok_t is None:
        last_tok_t = t_end
    if comp_tokens <= 0:
        comp_tokens = max(1, chunk_count)

    ttft_ms = (first_tok_t - t0) * 1000.0
    e2e_ms = (t_end - t0) * 1000.0
    gen_ms = max(0.0, (last_tok_t - first_tok_t) * 1000.0)
    tpot_ms = gen_ms / float(max(1, comp_tokens - 1)) if comp_tokens > 1 else 0.0
    return {
        "ttft_ms": ttft_ms,
        "tpot_ms": tpot_ms,
        "e2e_ms": e2e_ms,
        "completion_tokens": float(comp_tokens),
    }


async def run_concurrency_sweep(
    *,
    base_url: str,
    api_key: str,
    payloads: list[dict[str, Any]],
    concurrency_levels: Sequence[int],
    requests_per_level: int,
    warmup: int,
) -> list[dict[str, Any]]:
    """Run async SSE streaming benchmark across all requested concurrency levels."""
    endpoint = base_url.rstrip("/") + "/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    max_conc = max(concurrency_levels)
    limits = httpx.Limits(max_connections=max_conc + 8, max_keepalive_connections=max_conc + 4)

    results: list[dict[str, Any]] = []
    async with httpx.AsyncClient(
        timeout=httpx.Timeout(300.0, connect=30.0), limits=limits
    ) as client:
        for i in range(warmup):
            await _stream_single_request(
                client,
                endpoint=endpoint,
                headers=headers,
                payload=payloads[i % len(payloads)],
            )

        for conc in concurrency_levels:
            sem = asyncio.Semaphore(conc)

            async def _bounded(idx: int, _sem: asyncio.Semaphore = sem) -> dict[str, float]:
                async with _sem:
                    return await _stream_single_request(
                        client,
                        endpoint=endpoint,
                        headers=headers,
                        payload=payloads[idx % len(payloads)],
                    )

            with NvidiaSmiVramMonitor() as vram_mon:
                t_wall0 = time.perf_counter()
                outcomes = await asyncio.gather(
                    *[_bounded(i) for i in range(requests_per_level)],
                    return_exceptions=True,
                )
                wall_s = max(time.perf_counter() - t_wall0, 1e-6)

            ok_rows = [o for o in outcomes if isinstance(o, dict)]
            failed = len(outcomes) - len(ok_rows)
            if not ok_rows:
                first_err = next(o for o in outcomes if isinstance(o, BaseException))
                raise RuntimeError(
                    f"All {requests_per_level} requests failed at concurrency={conc}: {first_err}"
                )

            ttfts = [r["ttft_ms"] for r in ok_rows]
            tpots = [r["tpot_ms"] for r in ok_rows if r["completion_tokens"] > 1]
            e2es = [r["e2e_ms"] for r in ok_rows]
            tot_tok = int(sum(r["completion_tokens"] for r in ok_rows))
            row = {
                "concurrency": conc,
                "requests_ok": len(ok_rows),
                "requests_failed": failed,
                "total_completion_tokens": tot_tok,
                "wall_clock_seconds": round(wall_s, 3),
                "ttft_p50_ms": round(_percentile(ttfts, 50.0), 2),
                "ttft_p95_ms": round(_percentile(ttfts, 95.0), 2),
                "tpot_ms": round(statistics.mean(tpots), 2) if tpots else 0.0,
                "e2e_p95_ms": round(_percentile(e2es, 95.0), 2),
                "throughput_tok_s": round(float(tot_tok) / wall_s, 2),
                "peak_vram_gib": vram_mon.peak_gib,
            }
            print(f"[Table 2 conc={conc}] {row}", flush=True)
            results.append(row)
    return results


def _format_markdown_table2(
    *,
    model: str,
    quantization_label: str,
    mode: str,
    provenance: dict[str, Any],
    levels: Sequence[dict[str, Any]],
) -> str:
    lines = [
        f"# Pure Localhost vLLM Serving Benchmark — Table 2 (`--mode {mode}`)",
        "",
        f"- **Model:** `{model}` (`{quantization_label}`) | **GPU:** `{provenance['gpu_type']}`",
        f"- **Git Commit:** `{provenance['git_commit']}` (dirty={provenance['git_dirty']})",
        f"- **Pixel Parity:** `IMAGE_DPI={IMAGE_DPI}`, "
        f"`VLM_MIN_PIXELS={VLM_MIN_PIXELS}`, `VLM_MAX_PIXELS={VLM_MAX_PIXELS}`",
        f"- **Timestamp UTC:** `{provenance['timestamp_utc']}`",
        "",
        "| Model & Quantization | GPU | Concurrency | TTFT p50 (ms) | TTFT p95 (ms) | "
        "TPOT (ms/tok) | Throughput (tok/s) | Peak VRAM (GiB) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in levels:
        vram_str = f"{r['peak_vram_gib']:.2f}" if r.get("peak_vram_gib") is not None else "N/A"
        lines.append(
            f"| `{model}` ({quantization_label}) | `{provenance['gpu_type']}` | "
            f"{r['concurrency']} | {r['ttft_p50_ms']:.2f} | {r['ttft_p95_ms']:.2f} | "
            f"{r['tpot_ms']:.2f} | {r['throughput_tok_s']:.2f} | {vram_str} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    load_dotenv(repo_root / ".env", override=False)

    parser = argparse.ArgumentParser(description="Table 2 Pure Localhost vLLM Serving Benchmark.")
    parser.add_argument(
        "--base-url",
        type=str,
        default=os.environ.get("VLLM_BASE_URL", "http://127.0.0.1:8000/v1"),
    )
    parser.add_argument(
        "--api-key",
        type=str,
        default=os.environ.get("VLLM_API_KEY", "not-needed"),
    )
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--quantization-label", type=str, default="FP8_DYNAMIC")
    parser.add_argument(
        "--manifest", type=Path, default=Path("data/processed/splits/test_manifest.json")
    )
    parser.add_argument("--mode", choices=["smoke", "full"], default="smoke")
    parser.add_argument("--concurrency", type=str, default=None)
    parser.add_argument("--requests-per-level", type=int, default=None)
    parser.add_argument("--warmup", type=int, default=None)
    parser.add_argument("--max-tokens", type=int, default=1536)
    parser.add_argument("--allow-remote-diagnostic", action="store_true")
    parser.add_argument("--gpu-type", type=str, default="auto")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--mlflow", action="store_true")
    args = parser.parse_args()

    clean_url = validate_localhost_url(args.base_url, allow_remote=args.allow_remote_diagnostic)
    conc_str = args.concurrency or ("1,4" if args.mode == "smoke" else "1,8,32")
    conc_levels = [int(x.strip()) for x in conc_str.split(",") if x.strip()]
    if not conc_levels or any(c < 1 for c in conc_levels):
        raise ValueError(f"Invalid concurrency levels: {conc_str}")

    req_per_lvl = (
        args.requests_per_level
        if args.requests_per_level is not None
        else (8 if args.mode == "smoke" else 32)
    )
    warmup = args.warmup if args.warmup is not None else (1 if args.mode == "smoke" else 2)
    m_path = args.manifest if args.manifest.is_absolute() else repo_root / args.manifest
    resolved_gpu = detect_runtime_gpu_label(args.gpu_type, fallback_cpu_label="CPU")

    if args.dry_run:
        obj = json.loads(m_path.read_text(encoding="utf-8"))
        avail = sum(1 for r in obj.get("records", []) if r.get("image_path"))
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "mode": args.mode,
                    "base_url": clean_url,
                    "model": args.model,
                    "quantization_label": args.quantization_label,
                    "concurrency_levels": conc_levels,
                    "requests_per_level": req_per_lvl,
                    "warmup": warmup,
                    "max_tokens": args.max_tokens,
                    "available_images": avail,
                    "recommended_vllm_serve_cmd": build_vllm_serve_cmd(args.model),
                },
                indent=2,
            )
        )
        return

    payloads, dvc_hash = _prepare_encoded_payloads(
        m_path,
        max_images=min(64, max(req_per_lvl, max(conc_levels))),
        max_tokens=args.max_tokens,
        model=args.model,
        repo_root=repo_root,
    )
    levels = asyncio.run(
        run_concurrency_sweep(
            base_url=clean_url,
            api_key=args.api_key,
            payloads=payloads,
            concurrency_levels=conc_levels,
            requests_per_level=req_per_lvl,
            warmup=warmup,
        )
    )

    prov = build_provenance(
        mode=args.mode,
        gpu_type=resolved_gpu,
        sample_size=req_per_lvl,
        dvc_data_hash=dvc_hash,
        repo_root=repo_root,
    )
    report = BenchmarkReport(
        provenance=prov,
        metrics={
            "base_url": clean_url,
            "model": args.model,
            "quantization_label": args.quantization_label,
            "max_tokens": args.max_tokens,
            "levels": levels,
        },
    )

    out_dir = repo_root / "reports" / ("smoke" if args.mode == "smoke" else "full")
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "phase3_table2_vllm_serving.json"
    md_path = out_dir / "phase3_table2_vllm_serving.md"
    json_path.write_text(
        json.dumps(report.model_dump(mode="json"), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    md_text = _format_markdown_table2(
        model=args.model,
        quantization_label=args.quantization_label,
        mode=args.mode,
        provenance=prov.model_dump(mode="json"),
        levels=levels,
    )
    md_path.write_text(md_text, encoding="utf-8")
    print(md_text)
    print(f"Saved Table 2 reports: {json_path} and {md_path}")

    if args.mlflow:
        import mlflow

        tracking_uri, used_local = resolve_mlflow_tracking_uri(repo_root)
        if used_local:
            print(f"[MLflow] Falling back to local store: {tracking_uri}")
        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment("findoc-vlm-phase3-table2")
        with mlflow.start_run(run_name=f"vllm-bench-{args.mode}"):
            mlflow.log_params(
                {
                    "mode": args.mode,
                    "model": args.model,
                    "quantization": args.quantization_label,
                    "gpu": resolved_gpu,
                }
            )
            for row in levels:
                c = row["concurrency"]
                mlflow.log_metric(f"c{c}_ttft_p95_ms", float(row["ttft_p95_ms"]))
                mlflow.log_metric(f"c{c}_tpot_ms", float(row["tpot_ms"]))
                mlflow.log_metric(f"c{c}_throughput_tok_s", float(row["throughput_tok_s"]))
            mlflow.log_artifact(str(json_path))
            mlflow.log_artifact(str(md_path))


if __name__ == "__main__":
    main()
