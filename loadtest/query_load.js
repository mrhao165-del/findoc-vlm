// FinDoc-VLM Phase 4 k6 Load Test (Table 4B: Semantic Cache OFF vs ON, 50 VUs)
//
// IMPORTANT before running the `USE_CACHE=true` scenario:
//   Flush ONLY Redis DB 0 (Semantic Cache) — NEVER run FLUSHALL (which wipes Celery DB 1!):
//     docker exec findoc-redis-stack redis-cli -n 0 FLUSHDB
//
// Example Docker invocations (`--profile loadtest`):
//   Smoke (5 VUs, 30s):
//     docker compose --profile loadtest run --rm -e USE_CACHE=true -e VUS=5 -e DURATION=30s -e RAMP_UP=2s k6 \
//       run --summary-export /reports/smoke/k6_smoke.json /scripts/query_load.js
//   Full Table 4B Cache OFF (50 VUs, 60s steady + 10s ramp-up):
//     docker compose --profile loadtest run --rm -e USE_CACHE=false -e VUS=50 -e DURATION=60s -e RAMP_UP=10s k6 \
//       run --summary-export /reports/full/k6_cache_off.json /scripts/query_load.js
//   Full Table 4B Cache ON (50 VUs, 60s steady + 10s ramp-up):
//     docker exec findoc-redis-stack redis-cli -n 0 FLUSHDB
//     docker compose --profile loadtest run --rm -e USE_CACHE=true -e VUS=50 -e DURATION=60s -e RAMP_UP=10s k6 \
//       run --summary-export /reports/full/k6_cache_on.json /scripts/query_load.js

import http from "k6/http";
import { check, sleep } from "k6";
import { Counter, Rate, Trend } from "k6/metrics";

const GATEWAY_URL = (__ENV.GATEWAY_URL || "http://gateway:8080").replace(/\/+$/, "");
const USE_CACHE = (__ENV.USE_CACHE || "true").toLowerCase() === "true";
const EXTRACT_STRUCTURED = (__ENV.EXTRACT_STRUCTURED || "false").toLowerCase() === "true";
const TARGET_VUS = parseInt(__ENV.VUS || "50", 10);
const STEADY_DURATION = __ENV.DURATION || "60s";
const RAMP_UP = __ENV.RAMP_UP || (TARGET_VUS >= 10 ? "10s" : "2s");
const RAMP_DOWN = __ENV.RAMP_DOWN || "5s";
const REQUEST_TIMEOUT = __ENV.REQUEST_TIMEOUT || "120s";

export const cacheHitRate = new Rate("cache_hit_rate");
export const fallbackRate = new Rate("fallback_rate");
export const crossTickerLeakage = new Counter("cross_ticker_leakage");
export const tunnelRttMs = new Trend("tunnel_rtt_ms", true);
export const vllmInferenceMs = new Trend("vllm_inference_ms", true);
export const retrievalMs = new Trend("retrieval_ms", true);
export const costUsdTotal = new Counter("cost_usd_total");

export const options = {
  stages: [
    { duration: RAMP_UP, target: TARGET_VUS },
    { duration: STEADY_DURATION, target: TARGET_VUS },
    { duration: RAMP_DOWN, target: 0 },
  ],
  thresholds: {
    cross_ticker_leakage: ["count==0"],
    http_req_failed: ["rate<0.02"],
  },
};

// Realistic Vietnamese financial queries targeting VN30 tickers indexed in `findoc_ocr_chunks`
const REPEATABLE_PARAPHRASE_POOL = [
  {
    query: "Doanh thu thuần và tổng tài sản năm 2024 của Vinamilk là bao nhiêu?",
    expectedTicker: "VNM",
    forbiddenTickers: ["HPG", "FPT", "VCB", "MBB", "SSI", "GAS", "ACB"],
  },
  {
    query: "Tổng tài sản và doanh thu thuần của VNM trong năm 2024 đạt bao nhiêu?",
    expectedTicker: "VNM",
    forbiddenTickers: ["HPG", "FPT", "VCB", "MBB", "SSI", "GAS", "ACB"],
  },
  {
    query: "Doanh thu của Vinamilk năm 2024 tính theo tỷ VND là bao nhiêu?",
    expectedTicker: "VNM",
    forbiddenTickers: ["HPG", "VND", "FPT", "VCB"],
  },
  {
    query: "Doanh thu thuần và lợi nhuận gộp năm 2024 của Hòa Phát là bao nhiêu?",
    expectedTicker: "HPG",
    forbiddenTickers: ["VNM", "FPT", "VCB", "MBB", "SSI", "GAS", "ACB"],
  },
  {
    query: "Lợi nhuận gộp và doanh thu thuần của HPG năm 2024 đạt mức nào?",
    expectedTicker: "HPG",
    forbiddenTickers: ["VNM", "FPT", "VCB", "MBB", "SSI", "GAS", "ACB"],
  },
  {
    query: "Tổng tài sản ngắn hạn và vốn chủ sở hữu năm 2024 của FPT là bao nhiêu?",
    expectedTicker: "FPT",
    forbiddenTickers: ["VNM", "HPG", "VCB", "MBB", "SSI"],
  },
  {
    query: "Vốn chủ sở hữu và tổng tài sản ngắn hạn của Tập đoàn FPT năm 2024 là bao nhiêu?",
    expectedTicker: "FPT",
    forbiddenTickers: ["VNM", "HPG", "VCB", "MBB", "SSI"],
  },
  {
    query: "Tổng tài sản và dư nợ cho vay khách hàng năm 2024 của Vietcombank là bao nhiêu?",
    expectedTicker: "VCB",
    forbiddenTickers: ["VNM", "HPG", "FPT", "MBB", "ACB"],
  },
  {
    query: "Thu nhập lãi thuần và tổng tài sản năm 2024 của MBBank là bao nhiêu?",
    expectedTicker: "MBB",
    forbiddenTickers: ["VNM", "HPG", "FPT", "VCB", "ACB"],
  },
  {
    query: "Tổng tài sản và doanh thu hoạt động năm 2024 của Chứng khoán SSI là bao nhiêu?",
    expectedTicker: "SSI",
    forbiddenTickers: ["VNM", "HPG", "FPT", "VCB", "VND"],
  },
  {
    query: "Doanh thu và lợi nhuận sau thuế năm 2024 của GAS là bao nhiêu?",
    expectedTicker: "GAS",
    forbiddenTickers: ["VNM", "HPG", "FPT", "VCB"],
  },
  {
    query: "Tổng tài sản và thu nhập lãi thuần năm 2024 của Ngân hàng Á Châu ACB là bao nhiêu?",
    expectedTicker: "ACB",
    forbiddenTickers: ["VNM", "HPG", "FPT", "VCB", "MBB"],
  },
];

// Identical template adversarial pairs (VNM vs HPG cosine > 0.95) to catch any cache leakage
const ADVERSARIAL_ISOLATION_PAIRS = [
  {
    query: "Doanh thu thuần năm 2024 của VNM là bao nhiêu?",
    expectedTicker: "VNM",
    forbiddenTickers: ["HPG"],
  },
  {
    query: "Doanh thu thuần năm 2024 của HPG là bao nhiêu?",
    expectedTicker: "HPG",
    forbiddenTickers: ["VNM"],
  },
];

// Multi-ticker comparisons (must trigger cache_bypass=true, never leak single-ticker cache)
const BYPASS_COMPARISON_POOL = [
  {
    query: "So sánh doanh thu thuần năm 2024 giữa VNM và HPG.",
    expectedTicker: null,
    forbiddenTickers: [],
    expectBypass: true,
  },
  {
    query: "So sánh tổng tài sản năm 2024 của FPT và MBB.",
    expectedTicker: null,
    forbiddenTickers: [],
    expectBypass: true,
  },
];

function selectTestCase() {
  const r = Math.random();
  if (r < 0.75) {
    return REPEATABLE_PARAPHRASE_POOL[
      Math.floor(Math.random() * REPEATABLE_PARAPHRASE_POOL.length)
    ];
  }
  if (r < 0.85) {
    return ADVERSARIAL_ISOLATION_PAIRS[
      Math.floor(Math.random() * ADVERSARIAL_ISOLATION_PAIRS.length)
    ];
  }
  return BYPASS_COMPARISON_POOL[
    Math.floor(Math.random() * BYPASS_COMPARISON_POOL.length)
  ];
}

function hasTickerWord(text, ticker) {
  if (!text || !ticker) return false;
  const re = new RegExp(`(^|[^A-Za-z0-9_])${ticker}([^A-Za-z0-9_]|$)`);
  return re.test(text);
}

function detectCrossTickerLeakage(data, testCase) {
  if (!testCase.expectedTicker) {
    return false;
  }
  const expected = testCase.expectedTicker.toUpperCase();
  const forbidden = new Set((testCase.forbiddenTickers || []).map((t) => t.toUpperCase()));

  // 1. Check structured extraction ticker against forbidden peer tickers & foreign 3-letter codes
  const extTicker = data.extraction && data.extraction.company_ticker
    ? String(data.extraction.company_ticker).trim().toUpperCase()
    : null;
  if (extTicker && (forbidden.has(extTicker) || (/^[A-Z]{3}$/.test(extTicker) && extTicker !== expected))) {
    return true;
  }

  // 2. Check every Qdrant citation ticker
  const citations = Array.isArray(data.citations) ? data.citations : [];
  for (let i = 0; i < citations.length; i += 1) {
    const cTicker = citations[i] && citations[i].ticker
      ? String(citations[i].ticker).trim().toUpperCase()
      : "";
    if (cTicker && (forbidden.has(cTicker) || (cTicker !== "UNKNOWN" && cTicker !== expected))) {
      return true;
    }
  }

  // 3. Check answer text against forbidden peer tickers (strip currency unit VND first, matching QueryNormalizer)
  const answerText = typeof data.answer === "string" ? data.answer : "";
  const sanitizedAnswer = answerText.replace(
    /(?:\b\d[\d.,]*\s*|\(\s*|\/\s*|\|\s*|đơn\s*vị\s*:?\s*|tỷ\s+|triệu\s+|nghìn\s+|ngàn\s+|billion_|million_|thousand_)vn[dđ](?!\w)/gi,
    " [UNIT] "
  );
  for (const badTicker of forbidden) {
    if (hasTickerWord(sanitizedAnswer, badTicker)) {
      return true;
    }
  }
  return false;
}

export default function () {
  const tc = selectTestCase();
  const payload = JSON.stringify({
    query: tc.query,
    pipeline: "ocr",
    use_cache: USE_CACHE,
    top_k: 5,
    extract_structured: EXTRACT_STRUCTURED,
  });

  const res = http.post(`${GATEWAY_URL}/v1/query`, payload, {
    headers: { "Content-Type": "application/json" },
    timeout: REQUEST_TIMEOUT,
  });

  const okStatus = check(res, {
    "status is 200": (r) => r.status === 200,
  });

  if (okStatus) {
    let data = null;
    try {
      data = res.json();
    } catch (_err) {
      data = null;
    }

    if (data && data.routing && data.telemetry) {
      cacheHitRate.add(Boolean(data.routing.cache_hit));
      fallbackRate.add(Boolean(data.routing.fallback_triggered));

      if (typeof data.telemetry.tunnel_rtt_ms === "number" && !data.routing.cache_hit) {
        tunnelRttMs.add(data.telemetry.tunnel_rtt_ms);
      }
      if (typeof data.telemetry.vllm_inference_ms === "number" && !data.routing.cache_hit) {
        vllmInferenceMs.add(data.telemetry.vllm_inference_ms);
      }
      if (typeof data.telemetry.retrieval_ms === "number") {
        retrievalMs.add(data.telemetry.retrieval_ms);
      }
      if (typeof data.telemetry.cost_usd === "number" && data.telemetry.cost_usd > 0) {
        costUsdTotal.add(data.telemetry.cost_usd);
      }

      const leaked = detectCrossTickerLeakage(data, tc);
      if (leaked) {
        crossTickerLeakage.add(1);
      }

      check(data, {
        "zero cross-ticker leakage": () => !leaked,
        "bypass respected for multi-ticker": (d) =>
          tc.expectBypass ? d.routing.cache_bypass === true && d.routing.cache_hit === false : true,
      });
    }
  }

  sleep(0.2);
}
