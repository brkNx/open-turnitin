(() => {
  const state = {
    selectedFile: null,
    currentReport: null,
    activeLayer: "both",
    focusedSourceId: null,
  };

  const $ = (id) => document.getElementById(id);

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function hexToRgba(hex, alpha) {
    const clean = hex.replace("#", "");
    const r = parseInt(clean.slice(0, 2), 16) || 225;
    const g = parseInt(clean.slice(2, 4), 16) || 29;
    const b = parseInt(clean.slice(4, 6), 16) || 72;
    return `rgba(${r}, ${g}, ${b}, ${alpha})`;
  }

  function switchView(viewName) {
    document.querySelectorAll(".view").forEach((el) => el.classList.remove("active"));
    document.querySelectorAll(".nav-btn").forEach((btn) => btn.classList.remove("active"));
    const viewEl = $(`view-${viewName}`);
    if (viewEl) viewEl.classList.add("active");
    const navBtn = document.querySelector(`.nav-btn[data-view="${viewName}"]`);
    if (navBtn) navBtn.classList.add("active");

    if (viewName === "repository") loadRepository();
    if (viewName === "history") loadHistory();
  }

  async function refreshHealth() {
    try {
      const res = await fetch("/api/health");
      const data = await res.json();
      $("repo-badge").textContent = data.repo_count ?? 0;
      $("health-pill").textContent = data.ai_model_loaded
        ? "Engine Ready · ONNX TMR Active"
        : "Engine Ready · ONNX Lazy-Load";
    } catch {
      $("health-pill").textContent = "Backend Offline";
    }
  }

  function updateWordCount() {
    const txt = $("text-input").value.trim();
    const count = txt ? txt.split(/\s+/).length : 0;
    $("live-word-count").textContent = `${count} words`;
  }

  function setSelectedFile(file) {
    state.selectedFile = file || null;
    if (file) {
      $("dropzone-label").textContent = `Selected: ${file.name} (${Math.round(file.size / 1024)} KB)`;
      $("clear-file-btn").classList.remove("hidden");
      if (!$("doc-title").value.trim()) {
        $("doc-title").value = file.name.replace(/\.[^.]+$/, "");
      }
    } else {
      $("dropzone-label").textContent = "Drop file here or click to browse (.pdf, .docx, .txt, .md)";
      $("clear-file-btn").classList.add("hidden");
      $("file-input").value = "";
    }
  }

  async function runAnalysis() {
    const textVal = $("text-input").value.trim();
    if (!state.selectedFile && textVal.length < 20) {
      showScanStatus("Provide a file or paste at least 20 characters of text.", true);
      return;
    }

    const btn = $("analyze-btn");
    btn.disabled = true;
    btn.textContent = "Scanning Sources & Running AI Model...";
    showScanStatus("Querying repository, academic APIs, web search, and ONNX AI classifier...", false);

    const form = new FormData();
    if (state.selectedFile) form.append("file", state.selectedFile);
    if (textVal) form.append("text", textVal);
    form.append("title", $("doc-title").value.trim());
    form.append("exclude_quotes", $("opt-quotes").checked);
    form.append("exclude_bibliography", $("opt-bib").checked);
    form.append("exclude_small_matches", $("opt-small").checked);
    form.append("min_match_words", $("opt-min-words").value || "8");
    form.append("check_web", $("opt-web").checked);
    form.append("check_academic", $("opt-academic").checked);
    form.append("check_local_repo", $("opt-repo").checked);
    form.append("save_to_repo", $("opt-save-repo").checked);

    try {
      const res = await fetch("/api/analyze", { method: "POST", body: form });
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.detail || "Analysis failed.");
      }
      $("scan-status").classList.add("hidden");
      renderReport(data);
      refreshHealth();
      switchView("report");
    } catch (err) {
      showScanStatus(err.message || "Request failed.", true);
    } finally {
      btn.disabled = false;
      btn.textContent = "Run Similarity & AI Scan";
    }
  }

  function showScanStatus(msg, isError) {
    const el = $("scan-status");
    el.textContent = msg;
    el.classList.remove("hidden", "error");
    if (isError) el.classList.add("error");
  }

  function renderReport(report) {
    state.currentReport = report;
    state.focusedSourceId = null;
    $("nav-report-btn").disabled = false;
    $("rep-title").textContent = report.title || "Untitled Report";
    $("rep-meta").textContent = `${report.word_count} words · ${report.created_at}`;

    const sim = report.similarity;
    const ai = report.ai_detection;

    $("sim-score-val").textContent = `${sim.overall_score}%`;
    $("sim-words-sub").textContent = `${sim.matched_words} / ${sim.eligible_words} eligible words`;
    $("ai-score-val").textContent = `${ai.overall_score}%`;
    $("ai-status-sub").textContent = ai.model_status === "onnx_tmr_loaded" ? "ONNX TMR + Stylometry" : "Stylometric Fallback";

    $("low-wc-warn").classList.toggle("hidden", !ai.low_word_count_warning);

    $("bd-internet").textContent = `${sim.breakdown.internet_pct}%`;
    $("bd-pubs").textContent = `${sim.breakdown.publications_pct}%`;
    $("bd-repo").textContent = `${sim.breakdown.repository_pct}%`;

    // Integrity flags
    const banner = $("integrity-banner");
    if (ai.integrity_flags && ai.integrity_flags.length > 0) {
      banner.innerHTML = ai.integrity_flags.map((f) => escapeHtml(f.message)).join("<br/>");
      banner.classList.remove("hidden");
    } else {
      banner.classList.add("hidden");
    }

    renderSourcesList(sim.sources || []);
    renderAIMetrics(ai);
    renderDocumentCanvas();
  }

  function renderSourcesList(sources) {
    const box = $("sources-list");
    if (!sources.length) {
      box.innerHTML = '<div class="card muted">No matching sources found above threshold.</div>';
      return;
    }
    box.innerHTML = sources
      .map((s) => {
        const urlLine = s.url
          ? `<a href="${escapeHtml(s.url)}" target="_blank" rel="noopener">${escapeHtml(s.url)}</a>`
          : escapeHtml(s.category);
        return `
          <div class="source-item" data-source-id="${escapeHtml(s.id)}">
            <div class="source-left">
              <span class="source-num" style="background:${s.color}">${s.index}</span>
              <div>
                <div class="source-title">${escapeHtml(s.title)}</div>
                <div class="source-meta">${escapeHtml(s.category)} · ${s.matched_words} words · ${urlLine}</div>
              </div>
            </div>
            <div class="source-pct" style="color:${s.color}">${s.match_pct}%</div>
          </div>
        `;
      })
      .join("");

    box.querySelectorAll(".source-item").forEach((el) => {
      el.addEventListener("click", (e) => {
        if (e.target.tagName === "A") return;
        const sid = el.getAttribute("data-source-id");
        focusSource(sid);
      });
    });
  }

  function focusSource(sid) {
    state.focusedSourceId = state.focusedSourceId === sid ? null : sid;
    renderDocumentCanvas();
    const first = document.querySelector(`.hl-sim[data-source-id="${CSS.escape(sid)}"]`);
    if (first) first.scrollIntoView({ behavior: "smooth", block: "center" });
  }

  function renderAIMetrics(ai) {
    const m = ai.metrics || {};
    const flaggedCount = (ai.sentences || []).filter((s) => s.label === "ai").length;
    const mixedCount = (ai.sentences || []).filter((s) => s.label === "mixed").length;
    $("ai-metrics-box").innerHTML = `
      <div class="metric-row"><span>Detector Model</span><strong>${escapeHtml(ai.model_name || "")}</strong></div>
      <div class="metric-row"><span>Mode</span><strong>${escapeHtml(ai.model_status || "")}</strong></div>
      <div class="metric-row"><span>Flagged AI Sentences</span><strong>${flaggedCount}</strong></div>
      <div class="metric-row"><span>Mixed / Uncertain Sentences</span><strong>${mixedCount}</strong></div>
      <div class="metric-row"><span>Sentence Burstiness (CV)</span><strong>${m.burstiness ?? 0}</strong></div>
      <div class="metric-row"><span>Type-Token Ratio (TTR)</span><strong>${m.ttr ?? 0}</strong></div>
      <div class="metric-row"><span>Hapax Legomena Ratio</span><strong>${m.hapax_ratio ?? 0}</strong></div>
      <div class="metric-row"><span>3-Gram Repetition</span><strong>${m.trigram_repetition ?? 0}</strong></div>
    `;
  }

  function renderDocumentCanvas() {
    const report = state.currentReport;
    if (!report) return;

    const text = report.text || "";
    const layer = state.activeLayer;
    const showSim = layer === "both" || layer === "similarity";
    const showAi = layer === "both" || layer === "ai";

    const simSpans = showSim ? (report.similarity.highlights || []) : [];
    const aiSents = showAi ? (report.ai_detection.sentences || []).filter((s) => s.label !== "human") : [];
    const excl = report.exclusions || [];

    const pts = new Set([0, text.length]);
    simSpans.forEach((s) => { pts.add(s.start); pts.add(s.end); });
    aiSents.forEach((s) => { pts.add(s.start); pts.add(s.end); });
    excl.forEach((e) => { pts.add(e.start); pts.add(e.end); });

    const boundaries = Array.from(pts).sort((a, b) => a - b);
    const seenBadgeForSpan = new Set();
    let htmlOut = "";

    for (let i = 0; i < boundaries.length - 1; i++) {
      const segStart = boundaries[i];
      const segEnd = boundaries[i + 1];
      if (segEnd <= segStart) continue;
      const chunk = text.slice(segStart, segEnd);

      const simHit = simSpans.find((s) => s.start <= segStart && s.end >= segEnd);
      const aiHit = aiSents.find((s) => s.start <= segStart && s.end >= segEnd);
      const isExcl = excl.some((e) => e.start <= segStart && e.end >= segEnd);

      if (!simHit && !aiHit && !isExcl) {
        htmlOut += escapeHtml(chunk);
        continue;
      }

      const classes = [];
      const styles = [];
      const attrs = [];

      if (isExcl) classes.push("hl-excluded");
      if (aiHit) {
        classes.push(aiHit.label === "ai" ? "hl-ai" : "hl-mixed");
        attrs.push(`title="AI Prob: ${Math.round(aiHit.ai_prob * 100)}% (${aiHit.label})"`);
      }

      let badgeHtml = "";
      if (simHit) {
        classes.push("hl-sim");
        if (state.focusedSourceId && state.focusedSourceId === simHit.source_id) {
          classes.push("hl-focus");
        }
        styles.push(`background-color:${hexToRgba(simHit.color, 0.16)}`);
        styles.push(`border-bottom-color:${simHit.color}`);
        attrs.push(`data-source-id="${escapeHtml(simHit.source_id)}"`);

        const spanKey = `${simHit.source_id}:${simHit.start}`;
        if (!seenBadgeForSpan.has(spanKey)) {
          seenBadgeForSpan.add(spanKey);
          badgeHtml = `<span class="hl-badge" style="background:${simHit.color}">${simHit.source_index}</span>`;
        }
      }

      const styleAttr = styles.length ? ` style="${styles.join(";")}"` : "";
      htmlOut += `<span class="${classes.join(" ")}"${styleAttr} ${attrs.join(" ")}>${badgeHtml}${escapeHtml(chunk)}</span>`;
    }

    const canvas = $("document-canvas");
    canvas.innerHTML = htmlOut;
    canvas.querySelectorAll(".hl-sim").forEach((el) => {
      el.addEventListener("click", () => {
        focusSource(el.getAttribute("data-source-id"));
      });
    });
  }

  async function loadRepository() {
    const res = await fetch("/api/repository");
    const docs = await res.json();
    $("repo-badge").textContent = docs.length;
    const list = $("repo-list");
    if (!docs.length) {
      list.innerHTML = '<div class="muted">No reference documents indexed yet.</div>';
      return;
    }
    list.innerHTML = docs
      .map(
        (d) => `
      <div class="repo-row">
        <div>
          <strong>${escapeHtml(d.title)}</strong>
          <div class="muted">${d.word_count} words · ${escapeHtml(d.created_at)}</div>
        </div>
        <button class="btn-danger" data-del-id="${d.id}">Delete</button>
      </div>`
      )
      .join("");

    list.querySelectorAll("[data-del-id]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const id = btn.getAttribute("data-del-id");
        await fetch(`/api/repository/${id}`, { method: "DELETE" });
        loadRepository();
        refreshHealth();
      });
    });
  }

  async function addRepoDoc() {
    const file = $("repo-file").files[0];
    const txt = $("repo-text").value.trim();
    const title = $("repo-title").value.trim();
    if (!file && txt.length < 20) {
      $("repo-msg").textContent = "Provide a file or at least 20 characters of text.";
      return;
    }
    const form = new FormData();
    if (file) form.append("file", file);
    if (txt) form.append("text", txt);
    if (title) form.append("title", title);

    const res = await fetch("/api/repository", { method: "POST", body: form });
    const data = await res.json();
    if (!res.ok) {
      $("repo-msg").textContent = data.detail || "Failed to index document.";
      return;
    }
    $("repo-title").value = "";
    $("repo-file").value = "";
    $("repo-text").value = "";
    $("repo-msg").textContent = `Indexed "${data.title}" (${data.fingerprint_count} Winnowing fingerprints).`;
    loadRepository();
    refreshHealth();
  }

  async function loadHistory() {
    const res = await fetch("/api/reports");
    const items = await res.json();
    const box = $("history-list");
    if (!items.length) {
      box.innerHTML = '<div class="muted">No scans recorded yet.</div>';
      return;
    }
    box.innerHTML = items
      .map(
        (r) => `
      <div class="history-row">
        <div>
          <strong>${escapeHtml(r.title)}</strong>
          <div class="muted">${r.word_count} words · ${escapeHtml(r.created_at)}</div>
        </div>
        <div style="display:flex;gap:12px;align-items:center">
          <span style="color:var(--sim);font-weight:700">${r.similarity_score}% Sim</span>
          <span style="color:var(--ai);font-weight:700">${r.ai_score}% AI</span>
          <button class="btn-secondary" data-open-report="${escapeHtml(r.id)}">Open</button>
        </div>
      </div>`
      )
      .join("");

    box.querySelectorAll("[data-open-report]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const rid = btn.getAttribute("data-open-report");
        const r = await fetch(`/api/reports/${rid}`);
        const report = await r.json();
        renderReport(report);
        switchView("report");
      });
    });
  }

  function bindEvents() {
    document.querySelectorAll(".nav-btn").forEach((btn) => {
      btn.addEventListener("click", () => switchView(btn.getAttribute("data-view")));
    });

    $("text-input").addEventListener("input", updateWordCount);

    const dz = $("dropzone");
    dz.addEventListener("click", (e) => {
      if (e.target === $("clear-file-btn")) return;
      $("file-input").click();
    });
    dz.addEventListener("dragover", (e) => { e.preventDefault(); dz.classList.add("dragover"); });
    dz.addEventListener("dragleave", () => dz.classList.remove("dragover"));
    dz.addEventListener("drop", (e) => {
      e.preventDefault();
      dz.classList.remove("dragover");
      if (e.dataTransfer.files && e.dataTransfer.files[0]) {
        setSelectedFile(e.dataTransfer.files[0]);
      }
    });
    $("file-input").addEventListener("change", (e) => {
      if (e.target.files && e.target.files[0]) setSelectedFile(e.target.files[0]);
    });
    $("clear-file-btn").addEventListener("click", (e) => {
      e.stopPropagation();
      setSelectedFile(null);
    });

    $("analyze-btn").addEventListener("click", runAnalysis);
    $("repo-add-btn").addEventListener("click", addRepoDoc);
    $("print-btn").addEventListener("click", () => window.print());

    document.querySelectorAll(".seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll(".seg-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.activeLayer = btn.getAttribute("data-layer");
        renderDocumentCanvas();
      });
    });

    document.querySelectorAll(".side-tab").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll(".side-tab").forEach((b) => b.classList.remove("active"));
        document.querySelectorAll(".side-panel").forEach((p) => p.classList.remove("active"));
        btn.classList.add("active");
        $(`panel-${btn.getAttribute("data-sidetab")}`).classList.add("active");
      });
    });
  }

  bindEvents();
  refreshHealth();
})();
