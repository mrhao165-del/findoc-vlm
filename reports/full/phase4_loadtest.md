# Phase 4 — Table 4B: End-to-End Gateway & Semantic Cache Load Test

## Provenance
- **Mode:** `full`
- **Git Commit:** `6f6f637` (`dirty=True`)
- **DVC Data Hash:** `f6a734d346570229`
- **GPU Type:** `Colab-L4-24GB`
- **vLLM Endpoint:** `https://institute-searched-curtis-vol.trycloudflare.com/v1`
- **Total Requests Evaluated:** `1814` (OFF=`572`, ON=`1242`)
- **Cross-Ticker Leakage Count:** `0`
- **Timestamp (UTC):** `2026-12-16T09:58:17.171336Z`
- **Langfuse Trace:** https://jp.cloud.langfuse.com/project/cmxpn7gx7001dad0ggbxbu81z/traces/a457c5bec9bb27cc86ce76f51bc5c13f

## Table 4B — End-to-End Gateway & Semantic Cache Load Test

| Scenario | Virtual Users | Cache Hit Rate (%) | RPS | E2E Latency p50 (ms) | E2E Latency p95 (ms) | Tunnel RTT p50 (ms) | Est. Cost Reduction (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Semantic Cache OFF | 50 | `0.0%` | `5.71` | `4089.89` | `36773.89` | `203.98` | `0.0%` |
| Semantic Cache ON (Threshold 0.92, Pre-filtered) | 50 | `83.74%` | `11.78` | `48.43` | `30570.74` | `181.50` | `48.64%` |

## Additional Telemetry Breakdown
- **Cache OFF:** `vllm_inference_p50=3617.98 ms`, `retrieval_p50=3.84 ms`, `fallback_rate=0.00%`, `http_failed_rate=0.00%`
- **Cache ON:** `vllm_inference_p50=22863.58 ms`, `retrieval_p50=0.00 ms`, `fallback_rate=0.00%`, `http_failed_rate=0.00%`
