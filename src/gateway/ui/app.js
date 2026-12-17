"use strict";

/**
 * FinDoc-VLM Consumer-First Native Web Frontend (ES6 Vanilla JS).
 *
 * Designed for non-technical end users:
 *  - Zero developer knobs, zero exposed technical jargon.
 *  - Single-tap guard while in-flight + single Stop button (`AbortController.abort()`).
 *  - Dedicated plain-Vietnamese HTTP 429 limit & 160s timeout handling.
 *  - Excel-safe CSV export with UTF-8 BOM (`\uFEFF`) and RFC-4180 escaping.
 *  - Contextual follow-up question suggestions after each answer.
 */

const HTTP_TIMEOUT_MS = 160000;
const HEALTH_TIMEOUT_MS = 10000;
const HISTORY_STORAGE_KEY = "findoc_vlm_recent_v2";
const MAX_HISTORY_ITEMS = 8;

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
  financial_note: "Thuyết minh báo cáo tài chính",
  other: "Báo cáo tài chính",
};

const ICONS = {
  check:
    '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="20 6 9 17 4 12"/></svg>',
  alert:
    '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>',
  info:
    '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="12" cy="12" r="10"/><line x1="12" y1="16" x2="12" y2="12"/><line x1="12" y1="8" x2="12.01" y2="8"/></svg>',
};

const state = {
  isLoading: false,
  controller: null,
  cancelledByUser: false,
  loadingTimers: [],
  lastPayload: null,
  lastQueryText: "",
  history: [],
};

const el = {};

function $(id) {
  return document.getElementById(id);
}

function getGatewayBaseUrl() {
  if (typeof window.__FINDOC_GATEWAY_URL__ === "string" && window.__FINDOC_GATEWAY_URL__.trim()) {
    return window.__FINDOC_GATEWAY_URL__.trim().replace(/\/+$/, "");
  }
  if (window.location.protocol === "http:" || window.location.protocol === "https:") {
    return window.location.origin.replace(/\/+$/, "");
  }
  return "http://127.0.0.1:8080";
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

/**
 * Clean any residual English enum strings (e.g. from cached responses) into natural Vietnamese.
 */
function humanizeAnswerText(rawText) {
  if (!rawText) return "Không tìm thấy thông tin phù hợp trong báo cáo tài chính.";
  return String(rawText)
    .replace(/\bbalance_sheet\b/g, "Bảng cân đối kế toán")
    .replace(/\bincome_statement\b/g, "Báo cáo kết quả kinh doanh")
    .replace(/\bcash_flow\b/g, "Báo cáo lưu chuyển tiền tệ")
    .replace(/\bfinancial_note\b/g, "Thuyết minh BCTC")
    .replace(/\bthousand_VND\b/g, "nghìn VND")
    .replace(/\bmillion_VND\b/g, "triệu VND")
    .replace(/\bbillion_VND\b/g, "tỷ VND")
    .replace(/kiểm tra kế toán:\s*verified/gi, "đã đối chiếu khớp")
    .replace(/kiểm tra kế toán:\s*not_applicable/gi, "trích đoạn báo cáo")
    .replace(/kiểm tra kế toán:\s*mismatch/gi, "cần đối chiếu lại");
}

function escapeCsvCell(value) {
  const str = value === null || value === undefined ? "" : String(value);
  if (/[",\r\n]/.test(str)) {
    return `"${str.replace(/"/g, '""')}"`;
  }
  return str;
}

/**
 * Generate UTF-8 BOM CSV compatible with Microsoft Excel on Windows for Vietnamese characters.
 */
function buildFinancialCsv(extraction) {
  const unitLabel = UNIT_LABELS_VI[extraction.currency_unit] || extraction.currency_unit || "";
  const headers = ["Mã số", "Chỉ tiêu", "Kỳ báo cáo", `Giá trị (${unitLabel})`, "Dòng tổng"];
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

function autoResizeTextarea() {
  el.queryInput.style.height = "auto";
  el.queryInput.style.height = `${Math.min(el.queryInput.scrollHeight, 180)}px`;
}

/**
 * Silent background health check — stays completely invisible while healthy.
 */
async function checkSilentHealth() {
  const ctrl = new AbortController();
  const timer = window.setTimeout(() => ctrl.abort(), HEALTH_TIMEOUT_MS);
  try {
    const resp = await fetch(`${getGatewayBaseUrl()}/health`, { method: "GET", signal: ctrl.signal });
    if (!resp.ok) throw new Error("unhealthy");
    const data = await resp.json();
    el.offlineBanner.hidden = data.status === "ok";
  } catch {
    el.offlineBanner.hidden = false;
  } finally {
    window.clearTimeout(timer);
  }
}

function showFeedback({ level, title, message, showRetry = false }) {
  el.feedbackBanner.hidden = false;
  el.feedbackBanner.classList.remove("is-warning", "is-error");
  if (level === "warning") el.feedbackBanner.classList.add("is-warning");
  if (level === "error") el.feedbackBanner.classList.add("is-error");

  // Web Interface Guidelines: use role="alert" for errors, role="status" for calm info
  el.feedbackBanner.setAttribute("role", level === "error" ? "alert" : "status");
  el.feedbackBanner.setAttribute("aria-live", level === "error" ? "assertive" : "polite");

  el.feedbackIcon.innerHTML = level === "info" ? ICONS.info : ICONS.alert;
  el.feedbackTitle.textContent = title;
  el.feedbackMessage.textContent = message;
  el.feedbackRetryBtn.hidden = !showRetry;
}

function hideFeedback() {
  el.feedbackBanner.hidden = true;
}

function clearLoadingTimers() {
  state.loadingTimers.forEach((id) => window.clearTimeout(id));
  state.loadingTimers = [];
}

function setLoadingState(loading) {
  state.isLoading = loading;
  el.submitBtn.hidden = loading;
  el.submitBtn.disabled = loading;
  el.stopBtn.hidden = !loading;
  el.loadingStrip.hidden = !loading;

  // Single-tap guard: disable starter cards, follow-up chips & recent items while in-flight
  document.querySelectorAll(".starter-card, .followup-chip, .history-item").forEach((btn) => {
    btn.disabled = loading;
  });

  clearLoadingTimers();
  if (loading) {
    el.loadingText.textContent = "Đang tìm trong báo cáo tài chính…";
    state.loadingTimers.push(
      window.setTimeout(() => {
        if (state.isLoading) el.loadingText.textContent = "Đang tổng hợp và đối chiếu số liệu…";
      }, 1800),
      window.setTimeout(() => {
        if (state.isLoading) {
          el.loadingText.textContent = "Hệ thống đang khởi động dữ liệu, vui lòng đợi thêm giây lát…";
        }
      }, 8000)
    );
  }
}

function stopActiveRequest() {
  if (!state.isLoading || !state.controller) return;
  state.cancelledByUser = true;
  state.controller.abort();
}

function setCompactMode(compact) {
  el.composerSection.classList.toggle("is-compact", compact);
  el.heroCopy.hidden = compact;
  el.coverageNote.hidden = compact;
  el.starterSection.hidden = compact;
  el.newQueryBtn.hidden = !compact;
  el.queryInput.rows = compact ? 1 : 2;
  autoResizeTextarea();
}

function renderTrustPill(accountingCheck) {
  el.trustSlot.innerHTML = "";
  if (!accountingCheck || accountingCheck.status === "not_applicable") {
    return;
  }

  const pill = document.createElement("span");
  if (accountingCheck.status === "verified") {
    pill.className = "trust-pill";
    pill.innerHTML = ICONS.check;
    const lbl = document.createElement("span");
    lbl.textContent = "Số liệu đã đối chiếu khớp";
    pill.appendChild(lbl);
  } else if (accountingCheck.status === "mismatch") {
    pill.className = "trust-pill is-warning";
    pill.innerHTML = ICONS.alert;
    const lbl = document.createElement("span");
    lbl.textContent = "Nên đối chiếu thêm trang báo cáo gốc";
    pill.appendChild(lbl);
  }
  el.trustSlot.appendChild(pill);
}

function renderKpiStrip(extraction) {
  el.kpiGrid.innerHTML = "";
  if (!extraction || !extraction.reported_totals) {
    el.kpiGrid.hidden = true;
    return;
  }

  const unitLabel = UNIT_LABELS_VI[extraction.currency_unit] || "";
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
    el.tableCard.hidden = true;
    return;
  }

  const stmtLabel = STATEMENT_LABELS_VI[extraction.statement_type] || "";
  const unitLabel = UNIT_LABELS_VI[extraction.currency_unit] || "";
  const metaParts = [];
  if (extraction.company_ticker) metaParts.push(extraction.company_ticker);
  if (extraction.fiscal_year) metaParts.push(`Năm ${extraction.fiscal_year}`);
  if (stmtLabel) metaParts.push(stmtLabel);
  if (unitLabel) metaParts.push(`Đơn vị: ${unitLabel}`);

  el.tableMeta.textContent = metaParts.join(" • ");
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

  el.tableCard.hidden = false;
}

function formatReadableDocName(docId) {
  if (!docId) return "Báo cáo tài chính công bố";
  return String(docId).replace(/\.pdf$/i, "").replace(/[_-]+/g, " ").trim();
}

function renderCitations(citations) {
  el.citationsList.innerHTML = "";
  const list = Array.isArray(citations) ? citations : [];
  el.citationsCount.textContent = String(list.length);

  if (list.length === 0) {
    const p = document.createElement("p");
    p.className = "muted-note";
    p.textContent = "Chưa có trang báo cáo trích dẫn cho câu hỏi này.";
    el.citationsList.appendChild(p);
    return;
  }

  list.forEach((cit) => {
    const card = document.createElement("div");
    card.className = "citation-card";

    const head = document.createElement("div");
    head.className = "citation-head";

    const tag = document.createElement("span");
    tag.className = "ticker-tag";
    tag.setAttribute("translate", "no");
    tag.textContent = cit.ticker || "VN30";

    const title = document.createElement("span");
    title.className = "citation-title";
    const yearTxt = cit.fiscal_year ? `Báo cáo năm ${cit.fiscal_year}` : "Báo cáo tài chính";
    const pageTxt = cit.page_num ? `Trang ${cit.page_num}` : "";
    title.textContent = [yearTxt, pageTxt].filter(Boolean).join(" — ");

    head.append(tag, title);

    const doc = document.createElement("div");
    doc.className = "citation-doc";
    doc.textContent = formatReadableDocName(cit.doc_id);
    doc.title = cit.doc_id || "";

    card.append(head, doc);
    el.citationsList.appendChild(card);
  });
}

function buildFollowUpSuggestions(data) {
  const ticker =
    (data.extraction && data.extraction.company_ticker) ||
    (Array.isArray(data.citations) && data.citations[0] && data.citations[0].ticker) ||
    "";
  const year =
    (data.extraction && data.extraction.fiscal_year) ||
    (Array.isArray(data.citations) && data.citations[0] && data.citations[0].fiscal_year) ||
    2024;

  if (ticker && ticker !== "UNKNOWN") {
    const peer = ticker === "VNM" ? "HPG" : "VNM";
    return [
      {
        label: `Lợi nhuận sau thuế của ${ticker} năm ${year}`,
        query: `Lợi nhuận sau thuế và doanh thu thuần của ${ticker} năm ${year} là bao nhiêu?`,
        structured: true,
      },
      {
        label: `Nợ phải trả & vốn chủ sở hữu ${ticker} ${year}`,
        query: `Cơ cấu nợ phải trả và vốn chủ sở hữu của ${ticker} năm ${year} là bao nhiêu?`,
        structured: true,
      },
      {
        label: `So sánh ${ticker} với ${peer} năm ${year}`,
        query: `So sánh doanh thu thuần và tổng tài sản của ${ticker} và ${peer} năm ${year}`,
        structured: false,
      },
    ];
  }

  return [
    {
      label: "Tổng tài sản Vinamilk 2024",
      query: "Tổng tài sản và doanh thu thuần của Vinamilk (VNM) năm 2024 là bao nhiêu?",
      structured: true,
    },
    {
      label: "Kết quả kinh doanh Hòa Phát 2024",
      query: "Tổng tài sản và lợi nhuận sau thuế của Hòa Phát (HPG) năm 2024 là bao nhiêu?",
      structured: true,
    },
  ];
}

function renderFollowUps(data) {
  el.followupChips.innerHTML = "";
  const suggestions = buildFollowUpSuggestions(data);
  if (suggestions.length === 0) {
    el.followupSection.hidden = true;
    return;
  }

  suggestions.forEach((item) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "followup-chip";
    btn.textContent = item.label;
    btn.disabled = state.isLoading;
    btn.addEventListener("click", () => {
      submitQuestion(item.query, item.structured);
    });
    el.followupChips.appendChild(btn);
  });

  el.followupSection.hidden = false;
}

function renderResult(data, queryText) {
  state.lastPayload = data;
  state.lastQueryText = queryText;

  hideFeedback();
  setCompactMode(true);
  el.resultWorkspace.hidden = false;

  renderTrustPill(data.accounting_check);
  el.answerText.textContent = humanizeAnswerText(data.answer);
  renderKpiStrip(data.extraction);
  renderFinancialTable(data.extraction);
  renderCitations(data.citations);
  renderFollowUps(data);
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
  const timeStr = new Intl.DateTimeFormat("vi-VN", {
    hour: "2-digit",
    minute: "2-digit",
  }).format(new Date());

  const entry = { query: queryText, time: timeStr, payload };
  state.history = [entry, ...state.history].slice(0, MAX_HISTORY_ITEMS);
  try {
    window.sessionStorage.setItem(HISTORY_STORAGE_KEY, JSON.stringify(state.history));
  } catch {
    // Ignore storage quota errors
  }
  renderHistory();
}

function renderHistory() {
  el.historyList.innerHTML = "";
  // Hide recent history card on first visit / single query to avoid redundant clutter
  el.historyCard.hidden = state.history.length < 2;
  if (state.history.length < 2) return;

  state.history.forEach((item) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "history-item";
    btn.disabled = state.isLoading;

    const qDiv = document.createElement("div");
    qDiv.className = "history-q";
    qDiv.textContent = item.query;

    const tDiv = document.createElement("div");
    tDiv.className = "history-time";
    tDiv.textContent = item.time;

    btn.append(qDiv, tDiv);
    btn.addEventListener("click", () => {
      if (state.isLoading) return;
      el.queryInput.value = item.query;
      autoResizeTextarea();
      renderResult(item.payload, item.query);
    });
    el.historyList.appendChild(btn);
  });
}

async function submitQuestion(rawQuery, extractStructured = true) {
  if (state.isLoading) return;

  const cleanQuery = (rawQuery || "").trim();
  if (!cleanQuery) {
    showFeedback({
      level: "warning",
      title: "Bạn chưa nhập câu hỏi",
      message: "Hãy nhập tên công ty và chỉ tiêu muốn tra cứu, hoặc nhấn một câu hỏi gợi ý bên dưới.",
    });
    el.queryInput.focus();
    return;
  }

  el.queryInput.value = cleanQuery;
  autoResizeTextarea();
  state.lastQueryText = cleanQuery;
  hideFeedback();

  // Strictly match `QueryRequest` (`extra="forbid"`) in src/contracts/api.py
  const requestBody = {
    query: cleanQuery,
    pipeline: "ocr",
    top_k: 4,
    use_cache: true,
    extract_structured: Boolean(extractStructured),
  };

  state.controller = new AbortController();
  state.cancelledByUser = false;
  const timeoutId = window.setTimeout(() => {
    if (state.controller) state.controller.abort();
  }, HTTP_TIMEOUT_MS);

  setLoadingState(true);

  try {
    const resp = await fetch(`${getGatewayBaseUrl()}/v1/query`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(requestBody),
      signal: state.controller.signal,
    });

    if (resp.status === 429) {
      showFeedback({
        level: "warning",
        title: "Bạn đang hỏi quá nhanh",
        message:
          "Bản dùng thử giới hạn tối đa 10 câu hỏi mỗi phút. Vui lòng đợi khoảng 1 phút rồi thử lại.",
        showRetry: true,
      });
      return;
    }

    if (!resp.ok) {
      showFeedback({
        level: "error",
        title: "Chưa thể trả lời câu hỏi này lúc này",
        message: "Dịch vụ tra cứu đang bận hoặc tạm thời không phản hồi. Vui lòng thử lại sau giây lát.",
        showRetry: true,
      });
      return;
    }

    const data = await resp.json();
    el.offlineBanner.hidden = true;
    renderResult(data, cleanQuery);
    saveHistoryEntry(cleanQuery, data);
  } catch (err) {
    if (err && err.name === "AbortError") {
      if (state.cancelledByUser) {
        showFeedback({
          level: "info",
          title: "Đã dừng tra cứu",
          message: "Bạn có thể sửa lại câu hỏi hoặc chọn một gợi ý khác.",
        });
      } else {
        showFeedback({
          level: "warning",
          title: "Phản hồi lâu hơn dự kiến",
          message: "Hệ thống đang khởi động lại để phục vụ bạn. Nhấn Thử lại để lấy kết quả nhanh hơn.",
          showRetry: true,
        });
      }
      return;
    }

    showFeedback({
      level: "error",
      title: "Không thể kết nối tới dịch vụ",
      message: "Vui lòng kiểm tra kết nối mạng và nhấn Thử lại.",
      showRetry: true,
    });
  } finally {
    window.clearTimeout(timeoutId);
    state.controller = null;
    setLoadingState(false);
  }
}

async function copyAnswer() {
  try {
    await navigator.clipboard.writeText(el.answerText.textContent || "");
    const label = el.copyAnswerBtn.querySelector("span");
    if (label) {
      label.textContent = "Đã sao chép";
      window.setTimeout(() => {
        label.textContent = "Sao chép";
      }, 1800);
    }
  } catch {
    showFeedback({
      level: "info",
      title: "Không thể sao chép tự động",
      message: "Bạn có thể bôi đen đoạn tóm tắt và nhấn Ctrl+C.",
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

function resetToHome() {
  if (state.isLoading) stopActiveRequest();
  hideFeedback();
  el.resultWorkspace.hidden = true;
  setCompactMode(false);
  el.queryInput.value = "";
  autoResizeTextarea();
  el.queryInput.focus();
}

function init() {
  el.brandHome = $("brand-home");
  el.newQueryBtn = $("new-query-btn");
  el.offlineBanner = $("offline-banner");
  el.offlineRetryBtn = $("offline-retry-btn");

  el.composerSection = $("composer-section");
  el.heroCopy = $("hero-copy");
  el.coverageNote = $("coverage-note");
  el.starterSection = $("starter-section");
  el.queryForm = $("query-form");
  el.queryInput = $("query-input");
  el.submitBtn = $("submit-btn");
  el.stopBtn = $("stop-btn");

  el.feedbackBanner = $("feedback-banner");
  el.feedbackIcon = $("feedback-icon");
  el.feedbackTitle = $("feedback-title");
  el.feedbackMessage = $("feedback-message");
  el.feedbackRetryBtn = $("feedback-retry-btn");
  el.loadingStrip = $("loading-strip");
  el.loadingText = $("loading-text");

  el.resultWorkspace = $("result-workspace");
  el.trustSlot = $("trust-slot");
  el.answerText = $("answer-text");
  el.copyAnswerBtn = $("copy-answer-btn");
  el.kpiGrid = $("kpi-grid");
  el.tableCard = $("table-card");
  el.tableMeta = $("table-meta");
  el.tableValueColHeader = $("table-value-col-header");
  el.finTableBody = $("fin-table-body");
  el.exportCsvBtn = $("export-csv-btn");
  el.followupSection = $("followup-section");
  el.followupChips = $("followup-chips");

  el.citationsCount = $("citations-count");
  el.citationsList = $("citations-list");
  el.historyCard = $("history-card");
  el.historyList = $("history-list");
  el.clearHistoryBtn = $("clear-history-btn");

  el.brandHome.addEventListener("click", (ev) => {
    ev.preventDefault();
    resetToHome();
  });
  el.newQueryBtn.addEventListener("click", resetToHome);
  el.offlineRetryBtn.addEventListener("click", checkSilentHealth);

  el.queryInput.addEventListener("input", autoResizeTextarea);
  el.queryInput.addEventListener("keydown", (ev) => {
    if (ev.key === "Enter" && !ev.shiftKey) {
      ev.preventDefault();
      submitQuestion(el.queryInput.value, true);
    }
  });

  el.queryForm.addEventListener("submit", (ev) => {
    ev.preventDefault();
    submitQuestion(el.queryInput.value, true);
  });

  el.stopBtn.addEventListener("click", stopActiveRequest);

  el.feedbackRetryBtn.addEventListener("click", () => {
    submitQuestion(state.lastQueryText || el.queryInput.value, true);
  });

  // One-click starter cards
  document.querySelectorAll(".starter-card").forEach((card) => {
    card.addEventListener("click", () => {
      if (state.isLoading) return;
      submitQuestion(card.dataset.query || "", card.dataset.structured !== "false");
    });
  });

  el.copyAnswerBtn.addEventListener("click", copyAnswer);
  el.exportCsvBtn.addEventListener("click", downloadCsv);

  el.clearHistoryBtn.addEventListener("click", () => {
    state.history = [];
    window.sessionStorage.removeItem(HISTORY_STORAGE_KEY);
    renderHistory();
  });

  // Keyboard shortcut Ctrl+K / Cmd+K to jump straight to question input
  document.addEventListener("keydown", (ev) => {
    if ((ev.ctrlKey || ev.metaKey) && ev.key.toLowerCase() === "k") {
      ev.preventDefault();
      el.queryInput.focus();
      el.queryInput.select();
    }
  });

  loadHistory();
  checkSilentHealth();
}

document.addEventListener("DOMContentLoaded", init);
