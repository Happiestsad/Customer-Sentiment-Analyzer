/* ==========================================================================
   PulseLens — Customer Sentiment Analyzer Frontend Logic
   ========================================================================== */

(() => {
  "use strict";

  const PRESETS = {
    positive: {
      product: "AeroSound Pro ANC Headphones",
      rating: "5",
      text: "Audio clarity is incredible and noise cancellation works like a charm! Battery easily lasts all week, and the memory foam earcups are super comfortable. Worth every penny!",
    },
    negative: {
      product: "VaultSync Smart Home Hub",
      rating: "1",
      text: "Stopped working after two weeks. The app crashes constantly, setup was a frustrating nightmare, and customer support completely ignored my emails. Total waste of money.",
    },
    neutral: {
      product: "BrewCraft Precision Espresso Maker",
      rating: "3",
      text: "It brews a decent cup of coffee and arrived on time, however the pump is slightly noisy and the water tank feels a bit small. Fine for the price.",
    },
    negation: {
      product: "TitanPack Travel Backpack",
      rating: "4",
      text: "I was worried the zippers would be flimsy, but they are actually not bad at all! Not overly heavy, though the shoulder straps are not very soft yet.",
    },
  };

  const state = {
    reviews: [],
    summary: null,
    filterSentiment: "All",
    filterProduct: "All",
    sortBy: "default",
    searchQuery: "",
    liveTimer: null,
  };

  // DOM helpers
  const $ = (sel) => document.querySelector(sel);
  const $$ = (sel) => Array.from(document.querySelectorAll(sel));

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function showToast(msg, duration = 2800) {
    const toast = $("#toast");
    toast.textContent = msg;
    toast.classList.remove("hidden");
    clearTimeout(showToast._t);
    showToast._t = setTimeout(() => toast.classList.add("hidden"), duration);
  }

  function sentimentColorVar(sentiment) {
    if (sentiment === "Positive") return "var(--pos)";
    if (sentiment === "Negative") return "var(--neg)";
    return "var(--neu)";
  }

  function buildHighlightedHtml(text, highlights) {
    if (!text) return '<span class="mono-muted">Type a review to inspect word-level sentiment signals...</span>';
    if (!Array.isArray(highlights) || highlights.length === 0) {
      return escapeHtml(text);
    }

    const sorted = [...highlights].sort((a, b) => a.start - b.start);
    let cursor = 0;
    let html = "";

    for (const h of sorted) {
      if (h.start < cursor || h.start >= text.length) continue;
      const end = Math.min(h.end, text.length);
      if (h.start > cursor) {
        html += escapeHtml(text.slice(cursor, h.start));
      }
      const snippet = text.slice(h.start, end);
      const roleClass = `tok-${h.role}`;
      const title =
        h.score !== 0
          ? `${h.role.toUpperCase()} (${h.score > 0 ? "+" : ""}${h.score})`
          : h.role.toUpperCase();
      html += `<span class="tok ${roleClass}" title="${escapeHtml(title)}">${escapeHtml(snippet)}</span>`;
      cursor = end;
    }

    if (cursor < text.length) {
      html += escapeHtml(text.slice(cursor));
    }
    return html;
  }

  // =========================================================================
  // Theme Management
  // =========================================================================
  function initTheme() {
    const saved = localStorage.getItem("pulselens-theme") || "dark";
    document.documentElement.setAttribute("data-theme", saved);
    $("#themeToggleBtn").addEventListener("click", () => {
      const current = document.documentElement.getAttribute("data-theme");
      const next = current === "dark" ? "light" : "dark";
      document.documentElement.setAttribute("data-theme", next);
      localStorage.setItem("pulselens-theme", next);
    });
  }

  // =========================================================================
  // Live Single Review Analyzer
  // =========================================================================
  function updateCharCounter() {
    const text = $("#reviewTextarea").value;
    const trimmed = text.trim();
    const words = trimmed ? trimmed.split(/\s+/).length : 0;
    $("#charCount").textContent = `${words} words · ${text.length} chars`;
  }

  function renderLiveResult(data) {
    const badge = $("#liveSentimentBadge");
    const cls = data.sentiment.toLowerCase();
    badge.className = `sentiment-badge large ${cls}`;
    badge.textContent = data.sentiment;

    const compoundSign = data.compound > 0 ? "+" : "";
    $("#liveCompoundPill").textContent = `${compoundSign}${data.compound.toFixed(2)}`;
    $("#liveSummaryText").textContent = data.summary || "";

    // Confidence ring (circumference = 2 * pi * 34 ≈ 213.6)
    const circ = 213.6;
    const pct = Math.max(0, Math.min(100, data.confidence || 0));
    const ring = $("#confidenceRingFill");
    ring.style.strokeDashoffset = String(circ * (1 - pct / 100));
    ring.style.stroke = sentimentColorVar(data.sentiment);
    $("#liveConfidencePct").textContent = `${Math.round(pct)}%`;

    // Spectrum marker [-1, +1] -> [4%, 96%]
    const markerPct = Math.max(4, Math.min(96, ((data.compound + 1) / 2) * 100));
    $("#spectrumMarker").style.left = `${markerPct}%`;

    // Probability bars
    const probs = data.probabilities || { positive: 0, neutral: 100, negative: 0 };
    $("#probPosVal").textContent = `${probs.positive}%`;
    $("#probNeuVal").textContent = `${probs.neutral}%`;
    $("#probNegVal").textContent = `${probs.negative}%`;
    $("#probPosBar").style.width = `${probs.positive}%`;
    $("#probNeuBar").style.width = `${probs.neutral}%`;
    $("#probNegBar").style.width = `${probs.negative}%`;

    // Highlights
    $("#liveHighlightedText").innerHTML = buildHighlightedHtml(data.text, data.highlights);

    // Aspects
    const aspectContainer = $("#liveAspectPills");
    if (data.aspects && data.aspects.length > 0) {
      $("#liveAspectsBlock").classList.remove("hidden");
      aspectContainer.innerHTML = data.aspects
        .map(
          (a) =>
            `<span class="aspect-pill ${a.sentiment.toLowerCase()}" title="Keywords: ${escapeHtml(
              (a.mentions || []).join(", ")
            )}">${escapeHtml(a.aspect)}: <strong>${escapeHtml(a.sentiment)}</strong></span>`
        )
        .join("");
    } else {
      $("#liveAspectsBlock").classList.remove("hidden");
      aspectContainer.innerHTML = `<span class="mono-muted">No specific product aspect keywords detected.</span>`;
    }
  }

  async function runLiveAnalyze(addToDataset = false) {
    const text = $("#reviewTextarea").value.trim();
    const product = $("#productInput").value.trim() || "Custom Product";
    const ratingVal = $("#ratingInput").value;

    if (!text) {
      renderLiveResult({
        text: "",
        sentiment: "Neutral",
        compound: 0,
        confidence: 50,
        probabilities: { positive: 0, neutral: 100, negative: 0 },
        highlights: [],
        aspects: [],
        summary: "Enter a product review on the left to classify sentiment.",
      });
      return;
    }

    try {
      const resp = await fetch("/api/analyze", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          text,
          product,
          rating: ratingVal ? Number(ratingVal) : null,
        }),
      });
      const data = await resp.json();
      if (!resp.ok) {
        showToast(data.error || "Analysis failed.");
        return;
      }
      renderLiveResult(data);

      if (addToDataset) {
        const nextId =
          state.reviews.reduce((mx, r) => Math.max(mx, Number(r.id) || 0), 0) + 1;
        const entry = { ...data, id: nextId };
        const updatedInputs = [entry, ...state.reviews].map((r) => ({
          id: r.id,
          text: r.text,
          product: r.product,
          rating: r.rating,
        }));
        await rebatchAndRender(updatedInputs);
        showToast(`Added as ${data.sentiment} (${data.confidence}% conf.)`);
      }
    } catch (err) {
      showToast("Unable to reach sentiment API.");
    }
  }

  // =========================================================================
  // Dataset Batch Rendering & Visual Charts
  // =========================================================================
  async function rebatchAndRender(items) {
    if (!items || items.length === 0) {
      state.reviews = [];
      state.summary = {
        total: 0,
        counts: { Positive: 0, Neutral: 0, Negative: 0 },
        percentages: { Positive: 0, Neutral: 0, Negative: 0 },
        avg_compound: 0,
        aspects: [],
        distribution: [
          { label: "Very Neg", count: 0, tone: "negative" },
          { label: "Negative", count: 0, tone: "negative" },
          { label: "Neutral", count: 0, tone: "neutral" },
          { label: "Positive", count: 0, tone: "positive" },
          { label: "Very Pos", count: 0, tone: "positive" },
        ],
        top_positive_keywords: [],
        top_negative_keywords: [],
      };
      renderDashboard();
      return;
    }

    const resp = await fetch("/api/analyze/batch", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ reviews: items }),
    });
    const data = await resp.json();
    if (!resp.ok) {
      showToast(data.error || "Batch analysis error.");
      return;
    }
    state.reviews = data.results || [];
    state.summary = data.summary;
    renderDashboard();
  }

  function renderKPIs(summary) {
    $("#kpiTotal").textContent = summary.total;
    const avgSign = summary.avg_compound > 0 ? "+" : "";
    $("#kpiAvgScore").textContent = `Avg Polarity: ${avgSign}${summary.avg_compound.toFixed(2)}`;

    $("#kpiPosPct").textContent = `${summary.percentages.Positive}%`;
    $("#kpiPosCount").textContent = `${summary.counts.Positive} reviews`;

    $("#kpiNeuPct").textContent = `${summary.percentages.Neutral}%`;
    $("#kpiNeuCount").textContent = `${summary.counts.Neutral} reviews`;

    $("#kpiNegPct").textContent = `${summary.percentages.Negative}%`;
    $("#kpiNegCount").textContent = `${summary.counts.Negative} reviews`;
  }

  function renderDonutChart(summary) {
    const total = summary.total;
    const counts = summary.counts;
    const pcts = summary.percentages;
    const size = 152;
    const r = 56;
    const cx = size / 2;
    const cy = size / 2;
    const circ = 2 * Math.PI * r;

    const segments = [
      { key: "Positive", count: counts.Positive, pct: pcts.Positive, color: "var(--pos)" },
      { key: "Neutral", count: counts.Neutral, pct: pcts.Neutral, color: "var(--neu)" },
      { key: "Negative", count: counts.Negative, pct: pcts.Negative, color: "var(--neg)" },
    ];

    let offset = 0;
    const circles = total
      ? segments
          .filter((s) => s.count > 0)
          .map((s) => {
            const dash = (s.count / total) * circ;
            const gap = Math.max(0, circ - dash);
            const el = `<circle cx="${cx}" cy="${cy}" r="${r}" fill="none" stroke="${s.color}" stroke-width="18" stroke-dasharray="${dash.toFixed(
              2
            )} ${gap.toFixed(2)}" stroke-dashoffset="${(-offset).toFixed(2)}" transform="rotate(-90 ${cx} ${cy})" />`;
            offset += dash;
            return el;
          })
          .join("")
      : "";

    $("#donutChartContainer").innerHTML = `
      <svg width="${size}" height="${size}" viewBox="0 0 ${size} ${size}">
        <circle cx="${cx}" cy="${cy}" r="${r}" fill="none" stroke="var(--bg-inset)" stroke-width="18" />
        ${circles}
      </svg>
      <div class="donut-center">
        <span class="donut-center-val">${total ? `${pcts.Positive}%` : "—"}</span>
        <span class="donut-center-lbl">Positive</span>
      </div>
    `;

    $("#donutLegend").innerHTML = segments
      .map(
        (s) => `
        <div class="legend-row">
          <span class="dot" style="background:${s.color}"></span>
          <span>${s.key}</span>
          <span class="mono">${s.count} (${s.pct}%)</span>
        </div>
      `
      )
      .join("");
  }

  function renderHistogram(summary) {
    const bins = summary.distribution || [];
    const maxCount = Math.max(1, ...bins.map((b) => b.count));

    $("#histogramChart").innerHTML = bins
      .map((b) => {
        const heightPct = b.count === 0 ? 4 : Math.max(10, Math.round((b.count / maxCount) * 100));
        const fillColor =
          b.tone === "positive"
            ? "var(--pos)"
            : b.tone === "negative"
            ? "var(--neg)"
            : "var(--neu)";
        return `
          <div class="hist-col" title="${escapeHtml(b.range)}: ${b.count} reviews">
            <span class="hist-count">${b.count}</span>
            <div class="hist-bar-track">
              <div class="hist-bar-fill" style="height:${heightPct}%; background:${fillColor}"></div>
            </div>
            <span class="hist-label">${escapeHtml(b.label)}</span>
          </div>
        `;
      })
      .join("");
  }

  function renderAspectChart(summary) {
    const aspects = (summary.aspects || []).slice(0, 6);
    if (aspects.length === 0) {
      $("#aspectChart").innerHTML = `<span class="mono-muted">No aspect mentions found yet.</span>`;
      return;
    }

    $("#aspectChart").innerHTML = aspects
      .map((a) => {
        const total = Math.max(1, a.total);
        const posW = (a.positive / total) * 100;
        const neuW = (a.neutral / total) * 100;
        const negW = (a.negative / total) * 100;
        const avgSign = a.avg_score > 0 ? "+" : "";
        return `
          <div class="aspect-row" title="${a.positive} Pos · ${a.neutral} Neu · ${a.negative} Neg">
            <div class="aspect-row-head">
              <span>${escapeHtml(a.aspect)}</span>
              <span class="mono-muted">${a.total} mentions · ${avgSign}${a.avg_score.toFixed(2)}</span>
            </div>
            <div class="aspect-stacked-bar">
              <div class="seg-pos" style="width:${posW}%"></div>
              <div class="seg-neu" style="width:${neuW}%"></div>
              <div class="seg-neg" style="width:${negW}%"></div>
            </div>
          </div>
        `;
      })
      .join("");
  }

  function renderDrivers(summary) {
    const posList = summary.top_positive_keywords || [];
    const negList = summary.top_negative_keywords || [];

    $("#topPositiveDrivers").innerHTML = posList.length
      ? posList
          .map(
            (k) =>
              `<span class="driver-chip"><span class="dot dot-pos"></span>${escapeHtml(
                k.word
              )}<span class="driver-count">${k.count}</span></span>`
          )
          .join("")
      : `<span class="mono-muted">No positive drivers extracted yet.</span>`;

    $("#topNegativeDrivers").innerHTML = negList.length
      ? negList
          .map(
            (k) =>
              `<span class="driver-chip"><span class="dot dot-neg"></span>${escapeHtml(
                k.word
              )}<span class="driver-count">${k.count}</span></span>`
          )
          .join("")
      : `<span class="mono-muted">No negative drivers extracted yet.</span>`;
  }

  function populateProductFilter() {
    const select = $("#productFilter");
    const prev = state.filterProduct;
    const products = Array.from(new Set(state.reviews.map((r) => r.product).filter(Boolean))).sort();
    select.innerHTML =
      `<option value="All">All Products (${products.length})</option>` +
      products.map((p) => `<option value="${escapeHtml(p)}">${escapeHtml(p)}</option>`).join("");
    if (products.includes(prev)) {
      select.value = prev;
    } else {
      state.filterProduct = "All";
      select.value = "All";
    }
  }

  function renderFeed() {
    let items = [...state.reviews];

    if (state.filterSentiment !== "All") {
      items = items.filter((r) => r.sentiment === state.filterSentiment);
    }
    if (state.filterProduct !== "All") {
      items = items.filter((r) => r.product === state.filterProduct);
    }
    if (state.searchQuery) {
      const q = state.searchQuery.toLowerCase();
      items = items.filter(
        (r) =>
          r.text.toLowerCase().includes(q) ||
          (r.product || "").toLowerCase().includes(q)
      );
    }

    if (state.sortBy === "pos-desc") {
      items.sort((a, b) => b.compound - a.compound);
    } else if (state.sortBy === "neg-desc") {
      items.sort((a, b) => a.compound - b.compound);
    } else if (state.sortBy === "conf-desc") {
      items.sort((a, b) => b.confidence - a.confidence);
    }

    $("#feedCountLabel").textContent = `Showing ${items.length} of ${state.reviews.length} classified reviews`;

    const container = $("#reviewFeedList");
    if (items.length === 0) {
      container.innerHTML = `<div class="empty-state">No reviews match the current filters.</div>`;
      return;
    }

    container.innerHTML = items
      .map((r) => {
        const cls = r.sentiment.toLowerCase();
        const stars = r.rating ? `<span class="review-stars">${"★".repeat(r.rating)}${"☆".repeat(Math.max(0, 5 - r.rating))}</span>` : "";
        const sign = r.compound > 0 ? "+" : "";
        const aspectTags = (r.aspects || [])
          .slice(0, 3)
          .map(
            (a) =>
              `<span class="mini-aspect ${a.sentiment.toLowerCase()}">${escapeHtml(a.aspect)}: ${escapeHtml(
                a.sentiment
              )}</span>`
          )
          .join("");

        return `
          <article class="review-item" data-id="${escapeHtml(r.id)}">
            <div class="review-item-head">
              <div>
                <span class="review-product">${escapeHtml(r.product || "General Product")}</span>
                ${stars}
              </div>
              <div class="review-item-right">
                <span class="score-tag" title="Compound score">${sign}${r.compound.toFixed(2)}</span>
                <span class="sentiment-badge small ${cls}">${escapeHtml(r.sentiment)} · ${Math.round(
          r.confidence
        )}%</span>
                <button class="delete-review-btn" type="button" data-delete-id="${escapeHtml(
                  r.id
                )}" title="Remove review">✕</button>
              </div>
            </div>
            <div class="review-body">${buildHighlightedHtml(r.text, r.highlights)}</div>
            <div class="review-footer">
              <div class="mini-aspects">${aspectTags || '<span class="mono-muted">General feedback</span>'}</div>
              <span class="mono-muted">${r.word_count} words</span>
            </div>
          </article>
        `;
      })
      .join("");
  }

  function renderDashboard() {
    if (!state.summary) return;
    renderKPIs(state.summary);
    renderDonutChart(state.summary);
    renderHistogram(state.summary);
    renderAspectChart(state.summary);
    renderDrivers(state.summary);
    populateProductFilter();
    renderFeed();
  }

  // =========================================================================
  // Sample Loading, Batch Upload, & CSV Export
  // =========================================================================
  async function loadSamples(announce = false) {
    try {
      const resp = await fetch("/api/samples");
      const data = await resp.json();
      state.reviews = data.results || [];
      state.summary = data.summary;
      renderDashboard();
      if (announce) showToast(`Loaded ${state.reviews.length} sample product reviews`);
    } catch (err) {
      showToast("Failed to load sample dataset.");
    }
  }

  async function handleFileUpload(file) {
    if (!file) return;
    const formData = new FormData();
    formData.append("file", file);

    try {
      const resp = await fetch("/api/analyze/batch", {
        method: "POST",
        body: formData,
      });
      const data = await resp.json();
      if (!resp.ok) {
        showToast(data.error || "Could not parse uploaded file.");
        return;
      }
      state.reviews = data.results || [];
      state.summary = data.summary;
      renderDashboard();
      closeModal();
      showToast(`Analyzed ${state.reviews.length} reviews from ${file.name}`);
    } catch (err) {
      showToast("Error uploading file.");
    }
  }

  async function handleBulkPaste() {
    const raw = $("#bulkPasteTextarea").value;
    const lines = raw
      .split(/\r?\n/)
      .map((l) => l.trim())
      .filter(Boolean);
    if (lines.length === 0) {
      showToast("Please paste at least one non-empty line.");
      return;
    }

    const append = $("#appendBatchCheckbox").checked;
    const baseItems = append
      ? state.reviews.map((r) => ({ id: r.id, text: r.text, product: r.product, rating: r.rating }))
      : [];
    const offset = baseItems.reduce((mx, r) => Math.max(mx, Number(r.id) || 0), 0);
    const newItems = lines.map((line, i) => ({
      id: offset + i + 1,
      text: line,
      product: "Batch Import",
      rating: null,
    }));

    await rebatchAndRender([...newItems, ...baseItems]);
    closeModal();
    $("#bulkPasteTextarea").value = "";
    showToast(`Analyzed ${lines.length} pasted reviews`);
  }

  async function exportReport() {
    if (!state.reviews.length) {
      showToast("No reviews to export.");
      return;
    }
    try {
      const resp = await fetch("/api/export", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ results: state.reviews }),
      });
      const blob = await resp.blob();
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = "sentiment_analysis_report.csv";
      document.body.appendChild(a);
      a.click();
      a.remove();
      URL.revokeObjectURL(url);
      showToast("Exported sentiment_analysis_report.csv");
    } catch (err) {
      showToast("Failed to export report.");
    }
  }

  // Modal controls
  function openModal() {
    $("#batchModal").classList.remove("hidden");
  }
  function closeModal() {
    $("#batchModal").classList.add("hidden");
  }

  // =========================================================================
  // Event Wiring
  // =========================================================================
  function bindEvents() {
    // Presets
    $$("[data-preset]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const p = PRESETS[btn.dataset.preset];
        if (!p) return;
        $("#productInput").value = p.product;
        $("#ratingInput").value = p.rating;
        $("#reviewTextarea").value = p.text;
        updateCharCounter();
        runLiveAnalyze(false);
      });
    });

    // Textarea live preview
    $("#reviewTextarea").addEventListener("input", () => {
      updateCharCounter();
      if ($("#liveAnalyzeToggle").checked) {
        clearTimeout(state.liveTimer);
        state.liveTimer = setTimeout(() => runLiveAnalyze(false), 240);
      }
    });

    $("#clearInputBtn").addEventListener("click", () => {
      $("#reviewTextarea").value = "";
      $("#ratingInput").value = "";
      updateCharCounter();
      runLiveAnalyze(false);
    });

    $("#analyzeAddBtn").addEventListener("click", () => runLiveAnalyze(true));

    // Feed filters
    $$(".filter-tab").forEach((tab) => {
      tab.addEventListener("click", () => {
        $$(".filter-tab").forEach((t) => t.classList.remove("active"));
        tab.classList.add("active");
        state.filterSentiment = tab.dataset.filter;
        renderFeed();
      });
    });

    $("#productFilter").addEventListener("change", (e) => {
      state.filterProduct = e.target.value;
      renderFeed();
    });

    $("#sortSelect").addEventListener("change", (e) => {
      state.sortBy = e.target.value;
      renderFeed();
    });

    $("#searchInput").addEventListener("input", (e) => {
      state.searchQuery = e.target.value.trim();
      renderFeed();
    });

    // Delete single review from feed
    $("#reviewFeedList").addEventListener("click", async (e) => {
      const btn = e.target.closest("[data-delete-id]");
      if (!btn) return;
      const targetId = String(btn.dataset.deleteId);
      const remaining = state.reviews
        .filter((r) => String(r.id) !== targetId)
        .map((r) => ({ id: r.id, text: r.text, product: r.product, rating: r.rating }));
      await rebatchAndRender(remaining);
      showToast("Review removed from dashboard");
    });

    // Topbar actions
    $("#resetSamplesBtn").addEventListener("click", () => loadSamples(true));
    $("#exportCsvBtn").addEventListener("click", exportReport);
    $("#openBatchModalBtn").addEventListener("click", openModal);
    $("#closeBatchModalBtn").addEventListener("click", closeModal);
    $("#batchModal").addEventListener("click", (e) => {
      if (e.target === $("#batchModal")) closeModal();
    });

    // Modal tabs
    $$(".modal-tab").forEach((tab) => {
      tab.addEventListener("click", () => {
        $$(".modal-tab").forEach((t) => t.classList.remove("active"));
        tab.classList.add("active");
        const mode = tab.dataset.modalTab;
        $("#tabUpload").classList.toggle("hidden", mode !== "upload");
        $("#tabPaste").classList.toggle("hidden", mode !== "paste");
      });
    });

    // Dropzone
    const dropzone = $("#fileDropzone");
    const fileInput = $("#batchFileInput");
    dropzone.addEventListener("click", () => fileInput.click());
    fileInput.addEventListener("change", () => {
      if (fileInput.files.length) handleFileUpload(fileInput.files[0]);
      fileInput.value = "";
    });
    dropzone.addEventListener("dragover", (e) => {
      e.preventDefault();
      dropzone.classList.add("dragover");
    });
    dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
    dropzone.addEventListener("drop", (e) => {
      e.preventDefault();
      dropzone.classList.remove("dragover");
      if (e.dataTransfer.files.length) handleFileUpload(e.dataTransfer.files[0]);
    });

    $("#runBulkPasteBtn").addEventListener("click", handleBulkPaste);
  }

  // Initialize
  document.addEventListener("DOMContentLoaded", () => {
    initTheme();
    bindEvents();
    updateCharCounter();
    runLiveAnalyze(false);
    loadSamples(false);
  });
})();
