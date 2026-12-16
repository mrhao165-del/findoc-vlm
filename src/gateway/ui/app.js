"use strict";

/**
 * FinDoc-VLM Native Web Frontend (ES6 Vanilla JS, zero bundler bloat).
 *
 * Key production safeguards:
 *  - Quick Ticker/Year dropdowns enrich the natural-language `query` cleanly without sending
 *    extra keys to strict `POST /v1/query`, keeping backend `QueryNormalizer` as Single Source of Truth.
 *  - Single-tap guard disables submit, starter cards, and history replay while in-flight,
 *    paired with an explicit Cancel button invoking `AbortController.abort()`.
 *  - Dedicated Vietnamese HTTP 429 Demo Rate Limit (10 RPM) and 160s cold-start timeout handling.
 *  - Excel-safe CSV export prefixed with UTF-8 BOM (`\uFEFF`) and RFC-4180 escaping.
 */

const HTTP_TIMEOUT_MS = 160000;
const HEALTH_TIMEOUT_MS = 12000;
const HISTORY_STORAGE_KEY = "findoc_vlm_session_history_v1";
const MAX_HISTORY_ITEMS = 8;

const TICKER_ALIASES_CHECK = {
  VNM: ["vnm", "vinamilk", "sữa việt nam"],
  HPG: ["hpg", "hòa phát", "hoa phat"],
  FPT: ["fpt"],
  VCB: ["vcb", "vietcombank", "ngoại thương"],
  MBB: ["mbb", "mbbank", "quân đội"],
  SSI: ["ssi"],
  GAS: ["gas", "pv gas", "khí việt nam"],
  VND: ["vndirect"],
  ACB: ["acb", "á châu"],
};

const TOTAL_LABELS_VI = {
  total_assets: "Tổng tài sản",
  total_liabilities_and_equity: "Tổng nguồn vốn",
  total_current_assets: "Tài sản ngắn hạn",
  total_non_current_assets: "Tài sản dài hạn",
  total_liabilities: "Nợ phải trả",
  total_equity: "Vốn chủ sở hữu",
  net_revenue: "Doanh thu thuần",
  cogs: "Giá vốn hàng bán",
  gross_profit: "Lợi nhuận gộp",
  beginning_cash: "Tiền đầu kỳ",
  net_cash_change: "Lưu chuyển tiền thuần",
  ending_cash: "Tiền cuối kỳ",
  invoice_subtotal: "Tổng trước thuế",
  invoice_tax: "Thuế GTGT",
  invoice_total: "Tổng thanh toán",
};

const UNIT_LABELS_VI = {
  VND: "VND",
  thousand_VND: "Nghìn VND",
  million_VND: "Triệu VND",
  billion_VND: "Tỷ VND",
  USD: "USD",
  unknown: "Theo báo cáo",
};

const STATEMENT_LABELS_VI = {
  balance_sheet: "Bảng cân đối kế toán",
  income_statement: "Báo cáo kết quả kinh doanh",
  cash_flow: "Báo cáo lưu chuyển tiền tệ",
  invoice: "Hóa đơn tài chính",
  financial_note: "Thuyết minh BCTC",
  other: "Tài liệu tài chính",
};

const ICONS = {
  check:
    '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="20 6 9 17 4 12"/></svg>',
  alert:
    '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>',
  info:
    '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="12" cy="12" r="10"/><line x1="12" y1="16" x2="12" y2="12"/><line x1="12" y1="8" x2="12.01" y2="8"/></svg>',
  bolt:
    '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2"/></svg>',
  shield:
    '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/></svg>',
  cpu:
    '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="4" y="4" width="16" height="16" rx="2"/><rect x="9" y="9" width="6" height="6"/><line x1="9" y1="1" x2="9" y2="4"/><line x1="15" y1="1" x2="15" y2="4"/><line x1="9" y1="20" x2="9" y2="23"/><line x1="15" y1="20" x2="15" y2="23"/><line x1="20" y1="9" x2="23" y2="9"/><line x1="20" y1="14" x2="23" y2="14"/><line x1="1" y1="9" x2="4" y2="9"/><line x1="1" y1="14" x2="4" y2="14"/></svg>',
};

const state = {
  isLoading: false,
  controller: null,
  cancelledByUser: false,
  elapsedTimer: null,
  stepTimer: null,
  lastPayload: null,
  lastQueryText: "",
  history: [],
};

const el = {};

function $(id) {
  return document.getElementById(id);
}

function defaultGatewayUrl() {
  if (typeof window.__FINDOC_GATEWAY_URL__ === "string" && window.__FINDOC_GATEWAY_URL__.trim()) {
    return window.__FINDOC_GATEWAY_URL__.trim();
  }
  if (window.location.protocol === "http:" || window.location.protocol === "https:") {
    return window.location.origin;
  }
  return "http://127.0.0.1:8080";
}

function getGatewayBaseUrl() {
  const raw = (el.gatewayUrlInput.value || defaultGatewayUrl()).trim();
  return raw.replace(/\/+$/, "");
}

/**
 * Compose final natural-language query when user picks quick Ticker/Year dropdowns.
 * Never adds non-schema keys to POST /v1/query; backend QueryNormalizer remains Single Source of Truth.
 */
function buildEnrichedQuery(rawQuery, selectedTicker, selectedYear) {
  const base = rawQuery.trim();
  if (!base) return "";

  const lower = base.toLowerCase();
  const additions = [];

  if (selectedTicker) {
    const tk = selectedTicker.trim().toUpperCase();
    const aliases = TICKER_ALIASES_CHECK[tk] || [tk.toLowerCase()];
    const hasTickerMention =
      (tk !== "VND" && new RegExp(`\\b${tk.toLowerCase()}\\b`, "i").test(lower)) ||
      (tk === "VND" && /\bmã\s+vnd\b|\bvndirect\b/i.test(lower)) ||
      aliases.some((alias) => lower.includes(alias));
    if (!hasTickerMention) {
      additions.push(`mã ${tk}`);
    }
  }

  if (selectedYear) {
    const yr = String(selectedYear).trim();
    if (!new RegExp(`(?<!\\d)${yr}(?!\\d)`).test(base)) {
      additions.push(`năm ${yr}`);
    }
  }

  if (additions.length === 0) return base;
  const suffix = additions.join(" ");
  if (/[?!.]$/.test(base)) {
    return `${base.slice(0, -1)} (${suffix})${base.slice(-1)}`;
  }
  return `${base} (${suffix})`;
}

function formatVnNumber(value) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) {
    return "—";
  }
  const num = Number(value);
  const abs = Math.abs(num);
  const maxFrac = Number.isInteger(num) ? 0 : abs >= 1000 ? 1 : 2;
  return new Intl.NumberFormat("vi-VN", {
    minimumFractionDigits: 0,
    maximumFractionDigits: maxFrac,
  }).format(num);
}

function formatLatencyMs(ms) {
  if (ms === null || ms === undefined || Number.isNaN(Number(ms))) return "—";
  const val = Number(ms);
  if (val < 1000) return `${Math.round(val)} ms`;
  return `${(val / 1000).toFixed(2).replace(".", ",")} giây`;
}

function escapeCsvCell(value) {
  const str = value === null || value === undefined ? "" : String(value);
  if (/[",\r\n]/.test(str)) {
    return `"${str.replace(/"/g, '""')}"`;
  }
  return str;
}

/**
 * Generate UTF-8 BOM CSV compatible with Microsoft Excel on Windows for Vietnamese labels.
 */
function buildFinancialCsv(extraction) {
  const unitLabel = UNIT_LABELS_VI[extraction.currency_unit] || extraction.currency_unit || "";
  const headers = ["Mã số", "Chỉ tiêu tài chính", "Kỳ báo cáo", `Giá trị (${unitLabel})`, "Dòng tổng"];
  const rows = [headers.map(escapeCsvCell).join(",")];

  for (const item of extraction.line_items || []) {
    rows.push(
      [
        item.code || "",
        item.label_vi || "",
        item.period_label || "",
        item.value === null || item.value === undefined ? "" : item.value,
        item.is_total_row ? "Có" : "Không",
      ]
        .map(escapeCsvCell)
        .join(",")
    );
  }
  return `\uFEFF${rows.join("\r\n")}\r\n`;
}

function setStatusPill(kind, text) {
  el.statusPill.classList.remove("status-checking", "status-ok", "status-degraded", "status-error");
  el.statusPill.classList.add(`status-${kind}`);
  el.statusText.textContent = text;
}

async function checkGatewayHealth() {
  setStatusPill("checking", "Đang kiểm tra...");
  const url = `${getGatewayBaseUrl()}/health`;
  const ctrl = new AbortController();
  const timer = window.setTimeout(() => ctrl.abort(), HEALTH_TIMEOUT_MS);

  try {
    const resp = await fetch(url, { method: "GET", signal: ctrl.signal });
    if (!resp.ok) {
      throw new Error(`HTTP ${resp.status}`);
    }
    const data = await resp.json();
    const ok = data.status === "ok" && data.qdrant === "up" && data.redis === "up";
    if (ok) {
      setStatusPill("ok", "Hệ thống sẵn sàng");
    } else {
      setStatusPill("degraded", "Kết nối một phần");
    }
    el.healthDetailText.textContent =
      `status=${data.status} | qdrant=${data.qdrant} | redis=${data.redis} | ` +
      `vllm_configured=${data.vllm_configured} | commit=${data.git_commit || "n/a"}`;
  } catch (err) {
    setStatusPill("error", "Chưa kết nối");
    el.healthDetailText.textContent = `Không thể kết nối tới ${url}: ${err.message || err}`;
  } finally {
    window.clearTimeout(timer);
  }
}

function showAlert({ level, title, message, showRetry = false, showSettings = false }) {
  el.alertBanner.hidden = false;
  el.alertBanner.classList.remove("is-warning", "is-info");
  if (level === "warning") el.alertBanner.classList.add("is-warning");
  if (level === "info") el.alertBanner.classList.add("is-info");

  el.alertIcon.innerHTML = level === "info" ? ICONS.info : ICONS.alert;
  el.alertTitle.textContent = title;
  el.alertMessage.textContent = message;
  el.alertRetryBtn.hidden = !showRetry;
  el.alertSettingsBtn.hidden = !showSettings;
}

function hideAlert() {
  el.alertBanner.hidden = true;
}

function setLoadingState(loading) {
  state.isLoading = loading;
  el.submitBtn.disabled = loading;
  el.submitLabel.textContent = loading ? "Đang phân tích..." : "Phân tích";
  el.cancelBtn.hidden = !loading;
  el.loadingCard.hidden = !loading;

  // Single-tap guard: disable starter cards & history buttons while request is in-flight
  document.querySelectorAll(".starter-card, .history-item").forEach((btn) => {
    btn.disabled = loading;
  });

  if (loading) {
    startProgressAnimation();
  } else {
    stopProgressAnimation();
  }
}

function startProgressAnimation() {
  stopProgressAnimation();
  const startedAt = performance.now();
  const steps = Array.from(el.progressStepper.querySelectorAll(".step"));

  const updateStepVisual = (activeIdx) => {
    steps.forEach((node, idx) => {
      node.classList.toggle("is-done", idx < activeIdx);
      node.classList.toggle("is-active", idx === activeIdx);
    });
  };

  updateStepVisual(0);
  el.loadingElapsed.textContent = "0,0 giây";
  el.loadingSubtitle.textContent =
    "Hệ thống đang đọc dữ liệu báo cáo gốc và đối chiếu công thức kế toán.";

  state.elapsedTimer = window.setInterval(() => {
    const sec = (performance.now() - startedAt) / 1000;
    el.loadingElapsed.textContent = `${sec.toFixed(1).replace(".", ",")} giây`;
    if (sec >= 8) {
      el.loadingSubtitle.textContent =
        "Máy chủ GPU đang khởi động hoặc đang trích xuất bảng chi tiết (có thể mất 45–90 giây ở lần đầu).";
    }
  }, 150);

  const schedule = [
    { delay: 450, idx: 1 },
    { delay: 1100, idx: 2 },
    { delay: 2200, idx: 3 },
  ];
  state.stepTimer = schedule.map(({ delay, idx }) =>
    window.setTimeout(() => {
      if (state.isLoading) updateStepVisual(idx);
    }, delay)
  );
}

function stopProgressAnimation() {
  if (state.elapsedTimer !== null) {
    window.clearInterval(state.elapsedTimer);
    state.elapsedTimer = null;
  }
  if (Array.isArray(state.stepTimer)) {
    state.stepTimer.forEach((id) => window.clearTimeout(id));
    state.stepTimer = null;
  }
}

function cancelActiveRequest() {
  if (!state.isLoading || !state.controller) return;
  state.cancelledByUser = true;
  state.controller.abort();
}

function setCompactMode(compact) {
  el.composerSection.classList.toggle("is-compact", compact);
  el.heroCopy.hidden = compact;
  el.starterSection.hidden = compact;
  el.newQueryBtn.hidden = !compact;
}

function switchTab(tabName) {
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    const active = btn.dataset.tab === tabName;
    btn.classList.toggle("is-active", active);
    btn.setAttribute("aria-selected", String(active));
  });
  ["table", "json", "tech"].forEach((name) => {
    const panel = $(`tab-panel-${name}`);
    const active = name === tabName;
    panel.hidden = !active;
    panel.classList.toggle("is-active", active);
  });
}

function makePill(className, iconSvg, text) {
  const span = document.createElement("span");
  span.className = `pill ${className}`;
  span.innerHTML = iconSvg;
  const label = document.createElement("span");
  label.textContent = text;
  span.appendChild(label);
  return span;
}

function renderBadges(data) {
  el.badgeStrip.innerHTML = "";
  const routing = data.routing || {};
  const telemetry = data.telemetry || {};
  const acc = data.accounting_check || null;

  // 1. Accounting verification badge
  if (!acc) {
    el.badgeStrip.appendChild(
      makePill("pill-info", ICONS.info, "Hỏi đáp tóm tắt (không bật trích xuất bảng)")
    );
  } else if (acc.status === "verified") {
    const errTxt =
      acc.max_relative_error !== null && acc.max_relative_error !== undefined
        ? ` (sai số ${(Number(acc.max_relative_error) * 100).toFixed(2)}%)`
        : "";
    el.badgeStrip.appendChild(
      makePill("pill-verified", ICONS.check, `Khớp cân đối kế toán${errTxt}`)
    );
  } else if (acc.status === "mismatch") {
    el.badgeStrip.appendChild(
      makePill("pill-error", ICONS.alert, "Phát hiện lệch số liệu — đã đối chiếu chéo")
    );
  } else {
    el.badgeStrip.appendChild(
      makePill("pill-warning", ICONS.info, "Bảng trích đoạn (không có dòng tổng đối chiếu)")
    );
  }

  // 2. Cache / Speed badge
  const totalFmt = formatLatencyMs(telemetry.total_ms);
  if (routing.cache_hit) {
    el.badgeStrip.appendChild(
      makePill("pill-verified", ICONS.bolt, `Phản hồi từ bộ nhớ đệm • ${totalFmt}`)
    );
  } else if (routing.cache_bypass) {
    el.badgeStrip.appendChild(
      makePill("pill-info", ICONS.shield, `Bỏ qua bộ nhớ đệm (an toàn đa mã) • ${totalFmt}`)
    );
  } else {
    el.badgeStrip.appendChild(
      makePill("", ICONS.cpu, `Phân tích trực tiếp bằng AI • ${totalFmt}`)
    );
  }

  // 3. Fallback badge if triggered
  if (routing.fallback_triggered) {
    el.badgeStrip.appendChild(
      makePill("pill-warning", ICONS.alert, `Đã chuyển kiểm tra chéo: ${routing.model_used || "Gemini"}`)
    );
  }
}

function renderKpiStrip(extraction) {
  el.kpiGrid.innerHTML = "";
  if (!extraction || !extraction.reported_totals) {
    el.kpiGrid.hidden = true;
    return;
  }

  const unitLabel = UNIT_LABELS_VI[extraction.currency_unit] || extraction.currency_unit || "";
  const entries = Object.entries(extraction.reported_totals).filter(
    ([, val]) => val !== null && val !== undefined && !Number.isNaN(Number(val))
  );

  if (entries.length === 0) {
    el.kpiGrid.hidden = true;
    return;
  }

  entries.slice(0, 4).forEach(([key, val]) => {
    const tile = document.createElement("div");
    tile.className = "kpi-tile";

    const lbl = document.createElement("div");
    lbl.className = "kpi-label";
    lbl.textContent = TOTAL_LABELS_VI[key] || key;

    const num = document.createElement("div");
    num.className = "kpi-value";
    num.textContent = formatVnNumber(val);

    const unit = document.createElement("div");
    unit.className = "kpi-unit";
    unit.textContent = unitLabel;

    tile.append(lbl, num, unit);
    el.kpiGrid.appendChild(tile);
  });

  el.kpiGrid.hidden = false;
}

function renderFinancialTable(extraction) {
  el.finTableBody.innerHTML = "";
  const items = extraction && Array.isArray(extraction.line_items) ? extraction.line_items : [];

  if (!extraction || items.length === 0) {
    el.tableToolbar.hidden = true;
    el.tableScroll.hidden = true;
    el.tableEmptyState.hidden = false;
    el.tableEmptyText.textContent = extraction
      ? "Không phát hiện dòng chỉ tiêu chi tiết nào trong ngữ cảnh truy xuất."
      : "Câu hỏi này đang chạy ở chế độ tóm tắt nhanh (không trích xuất bảng số liệu).";
    el.rerunStructuredBtn.hidden = Boolean(extraction);
    return;
  }

  const stmtLabel = STATEMENT_LABELS_VI[extraction.statement_type] || extraction.statement_type || "";
  const unitLabel = UNIT_LABELS_VI[extraction.currency_unit] || extraction.currency_unit || "";
  const metaParts = [];
  if (extraction.company_ticker) metaParts.push(`Mã: ${extraction.company_ticker}`);
  if (extraction.fiscal_year) metaParts.push(`Năm: ${extraction.fiscal_year}`);
  if (stmtLabel) metaParts.push(stmtLabel);
  if (unitLabel) metaParts.push(`Đơn vị: ${unitLabel}`);

  el.tableMeta.textContent = metaParts.join("  •  ");
  el.tableValueColHeader.textContent = unitLabel ? `Giá trị (${unitLabel})` : "Giá trị";

  items.forEach((item) => {
    const tr = document.createElement("tr");
    if (item.is_total_row) tr.classList.add("is-total");

    const tdCode = document.createElement("td");
    tdCode.className = "col-code";
    tdCode.textContent = item.code || "—";

    const tdLabel = document.createElement("td");
    tdLabel.textContent = item.label_vi || "";

    const tdPeriod = document.createElement("td");
    tdPeriod.className = "col-period";
    tdPeriod.textContent = item.period_label || "—";

    const tdVal = document.createElement("td");
    tdVal.className = "col-num";
    tdVal.textContent = formatVnNumber(item.value);

    tr.append(tdCode, tdLabel, tdPeriod, tdVal);
    el.finTableBody.appendChild(tr);
  });

  el.tableToolbar.hidden = false;
  el.tableScroll.hidden = false;
  el.tableEmptyState.hidden = true;
}

function renderJsonAndTelemetry(data) {
  const extraction = data.extraction || null;
  el.jsonViewer.textContent = extraction
    ? JSON.stringify(extraction, null, 2)
    : "// Không có dữ liệu FinancialExtraction JSON (chế độ tóm tắt nhanh).";

  const routing = data.routing || {};
  const telemetry = data.telemetry || {};
  const acc = data.accounting_check || {};

  const items = [
    ["Mô hình AI sử dụng", routing.model_used || "—"],
    ["Trạng thái bộ nhớ đệm", routing.cache_hit ? "Cache Hit (Redis)" : routing.cache_bypass ? "Cache Bypass (Đa mã)" : "Cache Miss (Live)"],
    ["Fallback kiểm tra chéo", routing.fallback_triggered ? `Có (${routing.fallback_reason || "auto"})` : "Không (vLLM Primary)"],
    ["Kiểm tra kế toán", acc.status ? `${acc.status}${acc.details ? ` — ${acc.details}` : ""}` : "Không áp dụng"],
    ["Tổng thời gian phản hồi", formatLatencyMs(telemetry.total_ms)],
    ["Truy xuất Qdrant", formatLatencyMs(telemetry.retrieval_ms)],
    ["Suy luận vLLM GPU", telemetry.vllm_inference_ms != null ? formatLatencyMs(telemetry.vllm_inference_ms) : "0 ms (Cache)"],
    ["Độ trễ mạng Tunnel", telemetry.tunnel_rtt_ms != null ? formatLatencyMs(telemetry.tunnel_rtt_ms) : "Nội bộ"],
    ["Chi phí ước tính", `$${Number(telemetry.cost_usd || 0).toFixed(6)}`],
    ["Mã truy vết (Request ID)", data.request_id || "—"],
  ];

  el.techGrid.innerHTML = "";
  items.forEach(([label, val]) => {
    const box = document.createElement("div");
    box.className = "tech-item";
    const dt = document.createElement("dt");
    dt.textContent = label;
    const dd = document.createElement("dd");
    dd.className = "mono";
    dd.textContent = String(val);
    box.append(dt, dd);
    el.techGrid.appendChild(box);
  });
}

function renderCitations(citations) {
  el.citationsList.innerHTML = "";
  const list = Array.isArray(citations) ? citations : [];
  el.citationsCount.textContent = String(list.length);

  if (list.length === 0) {
    const p = document.createElement("p");
    p.className = "muted-note";
    p.textContent = "Không có trang tài liệu trích dẫn nào được trả về cho câu hỏi này.";
    el.citationsList.appendChild(p);
    return;
  }

  list.forEach((cit) => {
    const card = document.createElement("div");
    card.className = "citation-card";

    const top = document.createElement("div");
    top.className = "citation-top";

    const left = document.createElement("div");
    left.className = "citation-meta";
    const yearTxt = cit.fiscal_year ? `Năm ${cit.fiscal_year}` : "BCTC";
    const pageTxt = cit.page_num ? `Trang ${cit.page_num}` : "";
    left.innerHTML = `<span class="ticker-tag">${escapeHtml(cit.ticker || "VN30")}</span> `;
    const metaSpan = document.createElement("span");
    metaSpan.textContent = [yearTxt, pageTxt].filter(Boolean).join(" • ");
    left.appendChild(metaSpan);

    const pct = Math.max(0, Math.min(100, Math.round(Number(cit.score || 0) * 100)));
    const score = document.createElement("span");
    score.className = "citation-score mono";
    score.textContent = `${pct}%`;

    top.append(left, score);

    const bar = document.createElement("div");
    bar.className = "score-bar";
    const fill = document.createElement("div");
    fill.className = "score-bar-fill";
    fill.style.width = `${pct}%`;
    bar.appendChild(fill);

    const doc = document.createElement("div");
    doc.className = "citation-doc mono";
    doc.textContent = cit.doc_id || "unknown_doc";

    card.append(top, bar, doc);
    el.citationsList.appendChild(card);
  });
}

function escapeHtml(raw) {
  return String(raw)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function renderResult(data, queryText) {
  state.lastPayload = data;
  state.lastQueryText = queryText;

  hideAlert();
  setCompactMode(true);
  el.resultWorkspace.hidden = false;

  renderBadges(data);
  el.answerText.textContent = data.answer || "Không có câu trả lời được tạo.";
  renderKpiStrip(data.extraction);
  renderFinancialTable(data.extraction);
  renderJsonAndTelemetry(data);
  renderCitations(data.citations);

  switchTab("table");
}

function loadHistory() {
  try {
    const raw = window.sessionStorage.getItem(HISTORY_STORAGE_KEY);
    state.history = raw ? JSON.parse(raw) : [];
    if (!Array.isArray(state.history)) state.history = [];
  } catch {
    state.history = [];
  }
  renderHistory();
}

function saveHistoryEntry(queryText, payload) {
  const entry = {
    query: queryText,
    total_ms: payload?.telemetry?.total_ms ?? 0,
    cache_hit: Boolean(payload?.routing?.cache_hit),
    timestamp: new Date().toLocaleTimeString("vi-VN", { hour: "2-digit", minute: "2-digit" }),
    payload,
  };
  state.history = [entry, ...state.history].slice(0, MAX_HISTORY_ITEMS);
  try {
    window.sessionStorage.setItem(HISTORY_STORAGE_KEY, JSON.stringify(state.history));
  } catch {
    // Ignore storage quota errors cleanly
  }
  renderHistory();
}

function renderHistory() {
  el.historyList.innerHTML = "";
  el.clearHistoryBtn.hidden = state.history.length === 0;

  if (state.history.length === 0) {
    const p = document.createElement("p");
    p.className = "muted-note";
    p.textContent = "Các câu hỏi bạn vừa tra cứu sẽ lưu tại đây để dễ dàng so sánh tốc độ phản hồi.";
    el.historyList.appendChild(p);
    return;
  }

  state.history.forEach((item) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "history-item";
    btn.disabled = state.isLoading;

    const qDiv = document.createElement("div");
    qDiv.className = "history-q";
    qDiv.textContent = item.query;

    const meta = document.createElement("div");
    meta.className = "history-meta mono";
    const timeSpan = document.createElement("span");
    timeSpan.textContent = item.timestamp;

    const latSpan = document.createElement("span");
    latSpan.className = item.cache_hit ? "history-latency-hit" : "";
    latSpan.textContent = item.cache_hit
      ? `Cache • ${formatLatencyMs(item.total_ms)}`
      : formatLatencyMs(item.total_ms);

    meta.append(timeSpan, latSpan);
    btn.append(qDiv, meta);
    btn.addEventListener("click", () => {
      if (state.isLoading) return;
      el.queryInput.value = item.query;
      renderResult(item.payload, item.query);
    });
    el.historyList.appendChild(btn);
  });
}

async function submitAnalysis({ queryOverride = null, structuredOverride = null, cacheOverride = null } = {}) {
  if (state.isLoading) return;

  const rawText = queryOverride !== null ? queryOverride : el.queryInput.value;
  const ticker = queryOverride !== null ? "" : el.filterTicker.value;
  const year = queryOverride !== null ? "" : el.filterYear.value;
  const finalQuery = buildEnrichedQuery(rawText, ticker, year);

  if (!finalQuery) {
    showAlert({
      level: "warning",
      title: "Chưa có câu hỏi",
      message: "Vui lòng nhập câu hỏi về báo cáo tài chính VN30 hoặc chọn 1 thẻ gợi ý bên dưới.",
    });
    el.queryInput.focus();
    return;
  }

  if (structuredOverride !== null) {
    el.optExtractStructured.checked = Boolean(structuredOverride);
  }
  if (cacheOverride !== null) {
    el.optUseCache.checked = Boolean(cacheOverride);
  }

  el.queryInput.value = finalQuery;
  state.lastQueryText = finalQuery;
  hideAlert();

  // Strictly match `QueryRequest` (`extra="forbid"`) in src/contracts/api.py
  const requestBody = {
    query: finalQuery,
    pipeline: "ocr",
    top_k: Number(el.optTopK.value || 4),
    use_cache: Boolean(el.optUseCache.checked),
    extract_structured: Boolean(el.optExtractStructured.checked),
  };

  state.controller = new AbortController();
  state.cancelledByUser = false;
  const timeoutId = window.setTimeout(() => {
    if (state.controller) state.controller.abort();
  }, HTTP_TIMEOUT_MS);

  setLoadingState(true);
  const endpoint = `${getGatewayBaseUrl()}/v1/query`;

  try {
    const resp = await fetch(endpoint, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(requestBody),
      signal: state.controller.signal,
    });

    if (resp.status === 429) {
      showAlert({
        level: "warning",
        title: "Đã đạt giới hạn tốc độ chế độ Demo (10 câu hỏi/phút)",
        message: "Để bảo vệ tài nguyên GPU miễn phí, hệ thống giới hạn 10 yêu cầu mỗi phút. Vui lòng đợi khoảng 1 phút rồi thử lại.",
        showRetry: true,
      });
      return;
    }

    if (!resp.ok) {
      let detail = `HTTP ${resp.status}`;
      try {
        const errJson = await resp.json();
        if (errJson && errJson.detail) detail = String(errJson.detail);
      } catch {
        // Keep HTTP status fallback
      }
      showAlert({
        level: "error",
        title: resp.status === 503 ? "Dịch vụ phân tích AI tạm thời chưa sẵn sàng" : "Không thể hoàn tất yêu cầu",
        message: detail,
        showRetry: true,
        showSettings: true,
      });
      return;
    }

    const data = await resp.json();
    renderResult(data, finalQuery);
    saveHistoryEntry(finalQuery, data);
  } catch (err) {
    if (err && err.name === "AbortError") {
      if (state.cancelledByUser) {
        showAlert({
          level: "info",
          title: "Đã hủy yêu cầu phân tích",
          message: "Bạn có thể chỉnh sửa câu hỏi hoặc chọn một câu hỏi mẫu khác.",
        });
      } else {
        showAlert({
          level: "warning",
          title: "Hết thời gian chờ phản hồi (>160 giây)",
          message: "Máy chủ GPU đang khởi động từ chế độ tiết kiệm điện (cold start). Vui lòng bấm Thử lại — lần gửi kế tiếp sẽ phản hồi nhanh hơn.",
          showRetry: true,
        });
      }
      return;
    }

    showAlert({
      level: "error",
      title: "Không kết nối được tới máy chủ FinDoc-VLM",
      message: `Chi tiết lỗi: ${err && err.message ? err.message : String(err)}. Kiểm tra máy chủ API trong mục Cài đặt.`,
      showRetry: true,
      showSettings: true,
    });
  } finally {
    window.clearTimeout(timeoutId);
    state.controller = null;
    setLoadingState(false);
  }
}

async function copyTextWithFeedback(buttonEl, text, originalLabel) {
  try {
    await navigator.clipboard.writeText(text);
    const labelTarget = buttonEl.querySelector("span") || buttonEl;
    labelTarget.textContent = "Đã sao chép";
    window.setTimeout(() => {
      labelTarget.textContent = originalLabel;
    }, 1800);
  } catch {
    showAlert({
      level: "warning",
      title: "Trình duyệt chặn sao chép tự động",
      message: "Vui lòng bôi đen văn bản và nhấn Ctrl+C để sao chép thủ công.",
    });
  }
}

function downloadCsv() {
  const extraction = state.lastPayload && state.lastPayload.extraction;
  if (!extraction || !Array.isArray(extraction.line_items) || extraction.line_items.length === 0) {
    return;
  }
  const csvContent = buildFinancialCsv(extraction);
  const blob = new Blob([csvContent], { type: "text/csv;charset=utf-8;" });
  const url = URL.createObjectURL(blob);
  const ticker = (extraction.company_ticker || "VN30").replace(/[^A-Za-z0-9_-]/g, "");
  const year = extraction.fiscal_year || "BCTC";
  const a = document.createElement("a");
  a.href = url;
  a.download = `FinDoc_${ticker}_${year}.csv`;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
}

function toggleSettings(forceOpen = null) {
  const willOpen = forceOpen !== null ? forceOpen : el.settingsPanel.hidden;
  el.settingsPanel.hidden = !willOpen;
  el.settingsToggle.setAttribute("aria-expanded", String(willOpen));
}

function resetToOnboarding() {
  if (state.isLoading) cancelActiveRequest();
  hideAlert();
  el.resultWorkspace.hidden = true;
  setCompactMode(false);
  el.queryInput.value = "";
  el.filterTicker.value = "";
  el.filterYear.value = "";
  el.queryInput.focus();
}

function init() {
  el.brandHome = $("brand-home");
  el.statusPill = $("status-pill");
  el.statusText = $("status-text");
  el.newQueryBtn = $("new-query-btn");
  el.settingsToggle = $("settings-toggle");
  el.settingsPanel = $("settings-panel");
  el.settingsClose = $("settings-close");
  el.gatewayUrlInput = $("gateway-url-input");
  el.checkHealthBtn = $("check-health-btn");
  el.healthDetailText = $("health-detail-text");
  el.optUseCache = $("opt-use-cache");
  el.optExtractStructured = $("opt-extract-structured");
  el.optTopK = $("opt-top-k");
  el.optTopKValue = $("opt-top-k-value");

  el.composerSection = $("composer-section");
  el.heroCopy = $("hero-copy");
  el.starterSection = $("starter-section");
  el.queryForm = $("query-form");
  el.queryInput = $("query-input");
  el.filterTicker = $("filter-ticker");
  el.filterYear = $("filter-year");
  el.submitBtn = $("submit-btn");
  el.submitLabel = $("submit-label");
  el.cancelBtn = $("cancel-btn");

  el.alertBanner = $("alert-banner");
  el.alertIcon = $("alert-icon");
  el.alertTitle = $("alert-title");
  el.alertMessage = $("alert-message");
  el.alertRetryBtn = $("alert-retry-btn");
  el.alertSettingsBtn = $("alert-settings-btn");

  el.loadingCard = $("loading-card");
  el.loadingSubtitle = $("loading-subtitle");
  el.loadingElapsed = $("loading-elapsed");
  el.loadingCancelBtn = $("loading-cancel-btn");
  el.progressStepper = $("progress-stepper");

  el.resultWorkspace = $("result-workspace");
  el.badgeStrip = $("badge-strip");
  el.answerText = $("answer-text");
  el.copyAnswerBtn = $("copy-answer-btn");
  el.kpiGrid = $("kpi-grid");

  el.tableToolbar = $("table-toolbar");
  el.tableMeta = $("table-meta");
  el.tableScroll = $("table-scroll");
  el.finTableBody = $("fin-table-body");
  el.tableValueColHeader = $("table-value-col-header");
  el.tableEmptyState = $("table-empty-state");
  el.tableEmptyText = $("table-empty-text");
  el.rerunStructuredBtn = $("rerun-structured-btn");
  el.copyTableBtn = $("copy-table-btn");
  el.exportCsvBtn = $("export-csv-btn");
  el.jsonViewer = $("json-viewer");
  el.copyJsonBtn = $("copy-json-btn");
  el.techGrid = $("tech-grid");

  el.citationsCount = $("citations-count");
  el.citationsList = $("citations-list");
  el.historyList = $("history-list");
  el.clearHistoryBtn = $("clear-history-btn");

  el.gatewayUrlInput.value = defaultGatewayUrl();

  el.brandHome.addEventListener("click", (ev) => {
    ev.preventDefault();
    resetToOnboarding();
  });
  el.newQueryBtn.addEventListener("click", resetToOnboarding);
  el.statusPill.addEventListener("click", checkGatewayHealth);
  el.checkHealthBtn.addEventListener("click", checkGatewayHealth);
  el.settingsToggle.addEventListener("click", () => toggleSettings());
  el.settingsClose.addEventListener("click", () => toggleSettings(false));

  el.optTopK.addEventListener("input", () => {
    el.optTopKValue.textContent = el.optTopK.value;
  });

  el.queryForm.addEventListener("submit", (ev) => {
    ev.preventDefault();
    submitAnalysis();
  });

  el.queryInput.addEventListener("keydown", (ev) => {
    if (ev.key === "Enter" && !ev.shiftKey) {
      ev.preventDefault();
      submitAnalysis();
    }
  });

  // Global keyboard shortcut Ctrl+K / Cmd+K to focus search box
  document.addEventListener("keydown", (ev) => {
    if ((ev.ctrlKey || ev.metaKey) && ev.key.toLowerCase() === "k") {
      ev.preventDefault();
      el.queryInput.focus();
      el.queryInput.select();
    }
  });

  el.cancelBtn.addEventListener("click", cancelActiveRequest);
  el.loadingCancelBtn.addEventListener("click", cancelActiveRequest);

  el.alertRetryBtn.addEventListener("click", () => {
    submitAnalysis({ queryOverride: state.lastQueryText || el.queryInput.value });
  });
  el.alertSettingsBtn.addEventListener("click", () => toggleSettings(true));

  // One-click starter cards: fill & immediately run analysis
  document.querySelectorAll(".starter-card").forEach((card) => {
    card.addEventListener("click", () => {
      if (state.isLoading) return;
      el.filterTicker.value = "";
      el.filterYear.value = "";
      submitAnalysis({
        queryOverride: card.dataset.query || "",
        cacheOverride: card.dataset.cache !== "false",
        structuredOverride: card.dataset.structured === "true",
      });
    });
  });

  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
  });

  el.rerunStructuredBtn.addEventListener("click", () => {
    submitAnalysis({
      queryOverride: state.lastQueryText || el.queryInput.value,
      structuredOverride: true,
    });
  });

  el.copyAnswerBtn.addEventListener("click", () => {
    copyTextWithFeedback(el.copyAnswerBtn, el.answerText.textContent || "", "Sao chép");
  });

  el.copyTableBtn.addEventListener("click", () => {
    const ext = state.lastPayload && state.lastPayload.extraction;
    if (!ext) return;
    const tsv = (ext.line_items || [])
      .map((i) => `${i.code || ""}\t${i.label_vi || ""}\t${i.period_label || ""}\t${i.value ?? ""}`)
      .join("\n");
    copyTextWithFeedback(el.copyTableBtn, tsv, "Sao chép bảng");
  });

  el.exportCsvBtn.addEventListener("click", downloadCsv);

  el.copyJsonBtn.addEventListener("click", () => {
    copyTextWithFeedback(el.copyJsonBtn, el.jsonViewer.textContent || "", "Sao chép JSON");
  });

  el.clearHistoryBtn.addEventListener("click", () => {
    state.history = [];
    window.sessionStorage.removeItem(HISTORY_STORAGE_KEY);
    renderHistory();
  });

  loadHistory();
  checkGatewayHealth();
}

document.addEventListener("DOMContentLoaded", init);
