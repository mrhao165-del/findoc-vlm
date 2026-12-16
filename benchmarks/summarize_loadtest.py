"""Summarize k6 JSON load test outputs into provenance-stamped Table 4B JSON & Markdown."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.contracts.provenance import BenchmarkReport, RunMode, build_provenance


@dataclass(frozen=True, slots=True)
class K6ScenarioStats:
    """Extracted metrics for one k6 load test scenario (`Cache OFF` or `Cache ON`)."""

    label: str
    vus_max: int
    total_requests: int
    failed_rate: float
    rps: float
    e2e_p50_ms: float
    e2e_p95_ms: float
    cache_hit_rate_pct: float
    fallback_rate_pct: float
    tunnel_rtt_p50_ms: float
    vllm_inference_p50_ms: float
    retrieval_p50_ms: float
    cross_ticker_leakage: int
    total_cost_usd: float


def _metric_values(summary: dict[str, Any], name: str) -> dict[str, Any]:
    metrics = summary.get("metrics") or {}
    entry = metrics.get(name) or {}
    if isinstance(entry, dict) and isinstance(entry.get("values"), dict):
        return dict(entry["values"])
    if isinstance(entry, dict):
        return dict(entry)
    return {}


def parse_k6_summary(
    summary: dict[str, Any],
    *,
    label: str,
    default_vus: int = 50,
) -> K6ScenarioStats:
    """Parse k6 `--summary-export` JSON (supporting both nested `values` and flat formats)."""
    http_reqs = _metric_values(summary, "http_reqs")
    http_dur = _metric_values(summary, "http_req_duration")
    http_failed = _metric_values(summary, "http_req_failed")
    vus_max_vals = _metric_values(summary, "vus_max")
    cache_hit = _metric_values(summary, "cache_hit_rate")
    fallback = _metric_values(summary, "fallback_rate")
    tunnel_rtt = _metric_values(summary, "tunnel_rtt_ms")
    vllm_inf = _metric_values(summary, "vllm_inference_ms")
    retrieval = _metric_values(summary, "retrieval_ms")
    leakage = _metric_values(summary, "cross_ticker_leakage")
    cost = _metric_values(summary, "cost_usd_total")

    total_reqs = int(http_reqs.get("count", 0) or 0)
    rps = float(http_reqs.get("rate", 0.0) or 0.0)
    vus_max = int(vus_max_vals.get("max", vus_max_vals.get("value", default_vus)) or default_vus)
    failed_rate = float(http_failed.get("rate", http_failed.get("value", 0.0)) or 0.0)

    e2e_p50 = float(http_dur.get("med", http_dur.get("p(50)", 0.0)) or 0.0)
    e2e_p95 = float(http_dur.get("p(95)", 0.0) or 0.0)
    hit_pct = float(cache_hit.get("rate", cache_hit.get("value", 0.0)) or 0.0) * 100.0
    fb_pct = float(fallback.get("rate", fallback.get("value", 0.0)) or 0.0) * 100.0
    rtt_p50 = float(tunnel_rtt.get("med", tunnel_rtt.get("p(50)", 0.0)) or 0.0)
    inf_p50 = float(vllm_inf.get("med", vllm_inf.get("p(50)", 0.0)) or 0.0)
    ret_p50 = float(retrieval.get("med", retrieval.get("p(50)", 0.0)) or 0.0)
    leak_cnt = int(leakage.get("count", 0) or 0)
    total_cost = float(cost.get("count", 0.0) or 0.0)

    return K6ScenarioStats(
        label=label,
        vus_max=vus_max,
        total_requests=total_reqs,
        failed_rate=round(failed_rate, 6),
        rps=round(rps, 2),
        e2e_p50_ms=round(e2e_p50, 2),
        e2e_p95_ms=round(e2e_p95, 2),
        cache_hit_rate_pct=round(hit_pct, 2),
        fallback_rate_pct=round(fb_pct, 2),
        tunnel_rtt_p50_ms=round(rtt_p50, 2),
        vllm_inference_p50_ms=round(inf_p50, 2),
        retrieval_p50_ms=round(ret_p50, 2),
        cross_ticker_leakage=leak_cnt,
        total_cost_usd=round(total_cost, 6),
    )


def compute_cost_reduction_pct(off_stats: K6ScenarioStats, on_stats: K6ScenarioStats) -> float:
    """Compute per-request cost reduction (%) comparing Semantic Cache OFF vs ON."""
    if (
        off_stats.total_requests > 0
        and on_stats.total_requests > 0
        and off_stats.total_cost_usd > 0
    ):
        off_per_req = off_stats.total_cost_usd / float(off_stats.total_requests)
        on_per_req = on_stats.total_cost_usd / float(on_stats.total_requests)
        return round(max(0.0, (off_per_req - on_per_req) / off_per_req * 100.0), 2)
    return round(max(0.0, min(100.0, on_stats.cache_hit_rate_pct)), 2)


def render_table4b_markdown(
    *,
    report: BenchmarkReport,
    off_stats: K6ScenarioStats,
    on_stats: K6ScenarioStats,
    cost_reduction_pct: float,
    vllm_base_url: str,
    langfuse_trace_url: str | None = None,
) -> str:
    p = report.provenance
    lines = [
        "# Phase 4 — Table 4B: End-to-End Gateway & Semantic Cache Load Test",
        "",
        "## Provenance",
        f"- **Mode:** `{p.mode}`",
        f"- **Git Commit:** `{p.git_commit}` (`dirty={p.git_dirty}`)",
        f"- **DVC Data Hash:** `{p.dvc_data_hash}`",
        f"- **GPU Type:** `{p.gpu_type}`",
        f"- **vLLM Endpoint:** `{vllm_base_url}`",
        f"- **Total Requests Evaluated:** `{p.sample_size}` "
        f"(OFF=`{off_stats.total_requests}`, ON=`{on_stats.total_requests}`)",
        f"- **Cross-Ticker Leakage Count:** "
        f"`{off_stats.cross_ticker_leakage + on_stats.cross_ticker_leakage}`",
        f"- **Timestamp (UTC):** `{p.timestamp_utc}`",
    ]
    if langfuse_trace_url:
        lines.append(f"- **Langfuse Trace:** {langfuse_trace_url}")
    lines.extend(
        [
            "",
            "## Table 4B — End-to-End Gateway & Semantic Cache Load Test",
            "",
            "| Scenario | Virtual Users | Cache Hit Rate (%) | RPS | E2E Latency p50 (ms) "
            "| E2E Latency p95 (ms) | Tunnel RTT p50 (ms) | Est. Cost Reduction (%) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            f"| Semantic Cache OFF | {off_stats.vus_max} | `0.0%` | `{off_stats.rps:.2f}` "
            f"| `{off_stats.e2e_p50_ms:.2f}` | `{off_stats.e2e_p95_ms:.2f}` "
            f"| `{off_stats.tunnel_rtt_p50_ms:.2f}` | `0.0%` |",
            f"| Semantic Cache ON (Threshold 0.92, Pre-filtered) | {on_stats.vus_max} "
            f"| `{on_stats.cache_hit_rate_pct:.2f}%` | `{on_stats.rps:.2f}` "
            f"| `{on_stats.e2e_p50_ms:.2f}` | `{on_stats.e2e_p95_ms:.2f}` "
            f"| `{on_stats.tunnel_rtt_p50_ms:.2f}` | `{cost_reduction_pct:.2f}%` |",
            "",
            "## Additional Telemetry Breakdown",
            f"- **Cache OFF:** `vllm_inference_p50={off_stats.vllm_inference_p50_ms:.2f} ms`, "
            f"`retrieval_p50={off_stats.retrieval_p50_ms:.2f} ms`, "
            f"`fallback_rate={off_stats.fallback_rate_pct:.2f}%`, "
            f"`http_failed_rate={off_stats.failed_rate * 100.0:.2f}%`",
            f"- **Cache ON:** `vllm_inference_p50={on_stats.vllm_inference_p50_ms:.2f} ms`, "
            f"`retrieval_p50={on_stats.retrieval_p50_ms:.2f} ms`, "
            f"`fallback_rate={on_stats.fallback_rate_pct:.2f}%`, "
            f"`http_failed_rate={on_stats.failed_rate * 100.0:.2f}%`",
            "",
        ]
    )
    return "\n".join(lines)


def build_loadtest_report(
    *,
    cache_off_path: Path,
    cache_on_path: Path,
    mode: RunMode,
    vllm_base_url: str,
    gpu_type: str,
    dvc_data_hash: str,
    langfuse_trace_url: str | None = None,
    repo_root: Path | None = None,
) -> tuple[BenchmarkReport, str]:
    """Validate k6 summaries and produce provenance-stamped Table 4B report + Markdown."""
    clean_vllm_url = vllm_base_url.strip()
    if mode == "full" and (
        not clean_vllm_url
        or "mock" in clean_vllm_url.lower()
        or "dummy" in clean_vllm_url.lower()
    ):
        raise ValueError(
            "Refusing to emit `--mode full` Table 4B without a real live `--vllm-base-url`."
        )

    off_raw = json.loads(cache_off_path.read_text(encoding="utf-8"))
    on_raw = json.loads(cache_on_path.read_text(encoding="utf-8"))
    off_stats = parse_k6_summary(off_raw, label="Semantic Cache OFF")
    on_stats = parse_k6_summary(on_raw, label="Semantic Cache ON (Threshold 0.92, Pre-filtered)")

    total_reqs = off_stats.total_requests + on_stats.total_requests
    if total_reqs <= 0 or off_stats.total_requests <= 0 or on_stats.total_requests <= 0:
        raise ValueError("Both Cache OFF and Cache ON k6 summaries must contain > 0 requests.")

    total_leakage = off_stats.cross_ticker_leakage + on_stats.cross_ticker_leakage
    if mode == "full" and total_leakage > 0:
        raise ValueError(
            f"Refusing to sign off `--mode full` Table 4B: detected {total_leakage} "
            "cross-ticker cache leakage event(s)!"
        )

    cost_reduction_pct = compute_cost_reduction_pct(off_stats, on_stats)
    provenance = build_provenance(
        mode=mode,
        gpu_type=gpu_type,
        sample_size=total_reqs,
        dvc_data_hash=dvc_data_hash,
        repo_root=repo_root,
    )
    report = BenchmarkReport(
        provenance=provenance,
        metrics={
            "vllm_base_url": clean_vllm_url,
            "langfuse_trace_url": langfuse_trace_url,
            "cost_reduction_pct": cost_reduction_pct,
            "cross_ticker_leakage_total": total_leakage,
            "cache_off": {
                "vus_max": off_stats.vus_max,
                "total_requests": off_stats.total_requests,
                "failed_rate": off_stats.failed_rate,
                "rps": off_stats.rps,
                "e2e_p50_ms": off_stats.e2e_p50_ms,
                "e2e_p95_ms": off_stats.e2e_p95_ms,
                "cache_hit_rate_pct": 0.0,
                "fallback_rate_pct": off_stats.fallback_rate_pct,
                "tunnel_rtt_p50_ms": off_stats.tunnel_rtt_p50_ms,
                "vllm_inference_p50_ms": off_stats.vllm_inference_p50_ms,
                "retrieval_p50_ms": off_stats.retrieval_p50_ms,
                "cross_ticker_leakage": off_stats.cross_ticker_leakage,
                "total_cost_usd": off_stats.total_cost_usd,
            },
            "cache_on": {
                "vus_max": on_stats.vus_max,
                "total_requests": on_stats.total_requests,
                "failed_rate": on_stats.failed_rate,
                "rps": on_stats.rps,
                "e2e_p50_ms": on_stats.e2e_p50_ms,
                "e2e_p95_ms": on_stats.e2e_p95_ms,
                "cache_hit_rate_pct": on_stats.cache_hit_rate_pct,
                "fallback_rate_pct": on_stats.fallback_rate_pct,
                "tunnel_rtt_p50_ms": on_stats.tunnel_rtt_p50_ms,
                "vllm_inference_p50_ms": on_stats.vllm_inference_p50_ms,
                "retrieval_p50_ms": on_stats.retrieval_p50_ms,
                "cross_ticker_leakage": on_stats.cross_ticker_leakage,
                "total_cost_usd": on_stats.total_cost_usd,
            },
        },
    )
    md = render_table4b_markdown(
        report=report,
        off_stats=off_stats,
        on_stats=on_stats,
        cost_reduction_pct=cost_reduction_pct,
        vllm_base_url=clean_vllm_url,
        langfuse_trace_url=langfuse_trace_url,
    )
    return report, md


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize k6 Cache OFF/ON JSON into Table 4B.")
    parser.add_argument("--cache-off", type=Path, required=True)
    parser.add_argument("--cache-on", type=Path, required=True)
    parser.add_argument("--mode", choices=["smoke", "full"], default="smoke")
    parser.add_argument("--vllm-base-url", type=str, required=True)
    parser.add_argument("--gpu-type", type=str, default="Colab-L4-24GB")
    parser.add_argument("--dvc-data-hash", type=str, default="f6a734d346570229")
    parser.add_argument("--langfuse-trace-url", type=str, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()

    out_dir = args.out_dir or (Path("reports") / args.mode)
    out_dir.mkdir(parents=True, exist_ok=True)
    report, md = build_loadtest_report(
        cache_off_path=args.cache_off,
        cache_on_path=args.cache_on,
        mode=args.mode,
        vllm_base_url=args.vllm_base_url,
        gpu_type=args.gpu_type,
        dvc_data_hash=args.dvc_data_hash,
        langfuse_trace_url=args.langfuse_trace_url,
    )
    json_path = out_dir / "phase4_loadtest.json"
    md_path = out_dir / "phase4_loadtest.md"
    json_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    md_path.write_text(md, encoding="utf-8")
    print(f"Wrote {json_path} and {md_path}")
    print(md)


if __name__ == "__main__":
    main()
