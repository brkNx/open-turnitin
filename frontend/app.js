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
        ? "Motor Hazır · ONNX TMR Aktif"
        : "Motor Hazır · ONNX Beklemede";
    } catch {
      $("health-pill").textContent = "Sunucu Çevrimdışı";
    }
  }

  function updateWordCount(inputId, labelId) {
    const txt = $(inputId).value.trim();
    const count = txt ? txt.split(/\s+/).length : 0;
    $(labelId).textContent = `${count} kelime`;
  }

  function setSelectedFile(file) {
    state.selectedFile = file || null;
    if (file) {
      $("dropzone-label").textContent = `Seçildi: ${file.name} (${Math.round(file.size / 1024)} KB)`;
      $("clear-file-btn").classList.remove("hidden");
      if (!$("doc-title").value.trim()) {
        $("doc-title").value = file.name.replace(/\.[^.]+$/, "");
      }
    } else {
      $("dropzone-label").textContent = "Dosyayı buraya sürükleyin veya seçin (.pdf, .docx, .txt, .md)";
      $("clear-file-btn").classList.add("hidden");
      $("file-input").value = "";
    }
  }

  async function runAnalysis() {
    const textVal = $("text-input").value.trim();
    if (!state.selectedFile && textVal.length < 20) {
      showStatus("scan-status", "Lütfen bir dosya seçin veya en az 20 karakter metin yapıştırın.", true);
      return;
    }

    const btn = $("analyze-btn");
    btn.disabled = true;
    btn.textContent = "Kaynaklar Taranıyor & AI Modeli Çalışıyor...";
    showStatus("scan-status", "Yerel havuz, akademik indeksler, web araması ve ONNX AI dedektörü çalıştırılıyor...", false);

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
      if (!res.ok) throw new Error(data.detail || "Analiz başarısız.");
      $("scan-status").classList.add("hidden");
      renderReport(data);
      refreshHealth();
      switchView("report");
    } catch (err) {
      showStatus("scan-status", err.message || "İstek başarısız.", true);
    } finally {
      btn.disabled = false;
      btn.textContent = "Benzerlik & AI Taraması Başlat";
    }
  }

  function showStatus(elId, msg, isError) {
    const el = $(elId);
    el.textContent = msg;
    el.classList.remove("hidden", "error");
    if (isError) el.classList.add("error");
  }

  function renderReport(report) {
    state.currentReport = report;
    state.focusedSourceId = null;
    $("nav-report-btn").disabled = false;
    $("rep-title").textContent = report.title || "Başlıksız Rapor";
    $("rep-meta").textContent = `${report.word_count} kelime · ${report.created_at}`;

    const sim = report.similarity;
    const ai = report.ai_detection;

    const simPct = Math.min(100, Math.max(0, Number(sim.overall_score) || 0));
    const aiPct = Math.min(100, Math.max(0, Number(ai.overall_score) || 0));

    $("sim-score-val").textContent = `%${simPct}`;
    $("sim-bar-fill").style.width = `${simPct}%`;
    $("sim-words-sub").textContent = `${sim.matched_words} / ${sim.eligible_words} kelime eşleşti`;
    $("sim-queries-sub").textContent = sim.candidates_checked !== undefined
      ? `${sim.queries_run || 0} sorgu · ${sim.candidates_checked} aday kaynak tarandı`
      : "";

    $("ai-score-val").textContent = `%${aiPct}`;
    $("ai-bar-fill").style.width = `${aiPct}%`;
    const statusLabels = {
      onnx_dual_ensemble: "Dual ONNX Ensemble (TMR + HC3)",
      onnx_tmr_loaded: "ONNX TMR + Stilometri",
      onnx_hc3_loaded: "ONNX HC3 + Stilometri",
    };
    $("ai-status-sub").textContent = statusLabels[ai.model_status] || "Stilometrik Yedek";

    const simLevel = simPct < 15 ? "Düşük" : simPct < 35 ? "Orta" : "Yüksek";
    const aiLevel = aiPct < 20 ? "Ağırlıklı İnsan" : aiPct < 50 ? "Karma" : "Yüksek AI Sinyali";
    $("score-explain-box").innerHTML = `
      <strong>0–100% Ölçek Özeti:</strong> Benzerlik <strong>%${simPct} (${simLevel})</strong>
      — ${sim.eligible_words} kelimeden ${sim.matched_words} tanesi dış kaynaklarla eşleşti.
      AI Yazım <strong>%${aiPct} (${aiLevel})</strong>.
    `;

    $("low-wc-warn").classList.toggle("hidden", !ai.low_word_count_warning);

    $("bd-internet").textContent = `%${sim.breakdown.internet_pct}`;
    $("bd-pubs").textContent = `%${sim.breakdown.publications_pct}`;
    $("bd-repo").textContent = `%${sim.breakdown.repository_pct}`;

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
      box.innerHTML = '<div class="card muted">Eşik değerin üzerinde eşleşen kaynak bulunamadı.</div>';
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
                <div class="source-meta">${escapeHtml(s.category)} · ${s.matched_words} kelime · ${urlLine}</div>
              </div>
            </div>
            <div class="source-pct" style="color:${s.color}">%${s.match_pct}</div>
          </div>
        `;
      })
      .join("");

    box.querySelectorAll(".source-item").forEach((el) => {
      el.addEventListener("click", (e) => {
        if (e.target.tagName === "A") return;
        focusSource(el.getAttribute("data-source-id"));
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
    const tmrRow = m.tmr_avg != null ? `<div class="metric-row"><span>TMR-RAID Ortalaması</span><strong>%${Math.round(m.tmr_avg * 100)}</strong></div>` : "";
    const hc3Row = m.hc3_avg != null ? `<div class="metric-row"><span>ChatGPT-RoBERTa Ortalaması</span><strong>%${Math.round(m.hc3_avg * 100)}</strong></div>` : "";
    $("ai-metrics-box").innerHTML = `
      <div class="metric-row"><span>Dedektör Modeli</span><strong>${escapeHtml(ai.model_name || "")}</strong></div>
      <div class="metric-row"><span>Çalışma Modu</span><strong>${escapeHtml(ai.model_status || "")}</strong></div>
      ${tmrRow}
      ${hc3Row}
      <div class="metric-row"><span>AI İşaretli Cümle</span><strong>${flaggedCount}</strong></div>
      <div class="metric-row"><span>Şüpheli / Karışık Cümle</span><strong>${mixedCount}</strong></div>
      <div class="metric-row"><span>Cümle Ritim Değişkenliği (Burstiness)</span><strong>${m.burstiness ?? 0}</strong></div>
      <div class="metric-row"><span>Kelime Çeşitliliği (TTR)</span><strong>${m.ttr ?? 0}</strong></div>
      <div class="metric-row"><span>Tekil Kelime Oranı (Hapax)</span><strong>${m.hapax_ratio ?? 0}</strong></div>
      <div class="metric-row"><span>3-Gram Tekrar Oranı</span><strong>${m.trigram_repetition ?? 0}</strong></div>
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
        attrs.push(`title="AI Olasılığı: %${Math.round(aiHit.ai_prob * 100)} (${aiHit.label})"`);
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
      el.addEventListener("click", () => focusSource(el.getAttribute("data-source-id")));
    });
  }

  async function runHumanizer() {
    const raw = $("hum-input").value.trim();
    if (raw.length < 20) {
      showStatus("hum-status", "Lütfen en az 20 karakter metin girin.", true);
      return;
    }
    const btn = $("hum-run-btn");
    btn.disabled = true;
    btn.textContent = "Doğallaştırılıyor & AI Ölçülüyor...";
    showStatus("hum-status", "Metin yeniden yapılandırılıyor ve ONNX modeli ile tekrar ölçülüyor...", false);

    try {
      const res = await fetch("/api/humanize", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          text: raw,
          strength: $("hum-strength").value,
          base_url: $("hum-base-url").value.trim(),
          api_key: $("hum-api-key").value.trim(),
          model: $("hum-model").value.trim(),
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Doğallaştırma başarısız.");

      $("hum-output").value = data.humanized_text || "";
      $("hum-before-val").textContent = `%${data.before_ai_score}`;
      $("hum-after-val").textContent = `%${data.after_ai_score}`;
      $("hum-delta-val").textContent = `${data.delta > 0 ? "+" : ""}${data.delta}%`;
      $("hum-retention-val").textContent = `%${data.meaning_retention_pct ?? 100}`;
      $("hum-sents-val").textContent = `${data.sentences_improved ?? 0} / ${data.sentences_checked ?? 0}`;
      if (data.mode_used === "llm") {
        $("hum-mode-val").textContent = "Harici LLM";
      } else if (data.mode_used === "t5_onnx_detector_loop") {
        $("hum-mode-val").textContent = `T5 ONNX + Döngü (${data.changes_made})`;
      } else {
        $("hum-mode-val").textContent = `Çevrimdışı (${data.changes_made})`;
      }
      $("hum-score-strip").classList.remove("hidden");

      if (data.llm_error) {
        showStatus("hum-status", `Harici LLM hatası (${data.llm_error}); çevrimdışı motor kullanıldı.`, true);
      } else {
        $("hum-status").classList.add("hidden");
      }
    } catch (err) {
      showStatus("hum-status", err.message || "Hata oluştu.", true);
    } finally {
      btn.disabled = false;
      btn.textContent = "Metni Doğallaştır & AI Testi Yap";
    }
  }

  async function loadRepository() {
    const res = await fetch("/api/repository");
    const docs = await res.json();
    $("repo-badge").textContent = docs.length;
    const list = $("repo-list");
    if (!docs.length) {
      list.innerHTML = '<div class="muted">Henüz indekslenmiş referans belge yok.</div>';
      return;
    }
    list.innerHTML = docs
      .map(
        (d) => `
      <div class="repo-row">
        <div>
          <strong>${escapeHtml(d.title)}</strong>
          <div class="muted">${d.word_count} kelime · ${escapeHtml(d.created_at)}</div>
        </div>
        <button class="btn-danger" data-del-id="${d.id}">Sil</button>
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
      $("repo-msg").textContent = "Bir dosya seçin veya en az 20 karakter metin girin.";
      return;
    }
    const form = new FormData();
    if (file) form.append("file", file);
    if (txt) form.append("text", txt);
    if (title) form.append("title", title);

    const res = await fetch("/api/repository", { method: "POST", body: form });
    const data = await res.json();
    if (!res.ok) {
      $("repo-msg").textContent = data.detail || "Belge eklenemedi.";
      return;
    }
    $("repo-title").value = "";
    $("repo-file").value = "";
    $("repo-text").value = "";
    $("repo-msg").textContent = `"${data.title}" eklendi (${data.fingerprint_count} Winnowing parmak izi).`;
    loadRepository();
    refreshHealth();
  }

  async function loadHistory() {
    const res = await fetch("/api/reports");
    const items = await res.json();
    const box = $("history-list");
    if (!items.length) {
      box.innerHTML = '<div class="muted">Henüz tarama kaydı yok.</div>';
      return;
    }
    box.innerHTML = items
      .map(
        (r) => `
      <div class="history-row">
        <div>
          <strong>${escapeHtml(r.title)}</strong>
          <div class="muted">${r.word_count} kelime · ${escapeHtml(r.created_at)}</div>
        </div>
        <div style="display:flex;gap:12px;align-items:center">
          <span style="color:var(--sim);font-weight:700">%${r.similarity_score} Benzerlik</span>
          <span style="color:var(--ai);font-weight:700">%${r.ai_score} AI</span>
          <button class="btn-secondary" data-open-report="${escapeHtml(r.id)}">Aç</button>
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

    $("text-input").addEventListener("input", () => updateWordCount("text-input", "live-word-count"));
    $("hum-input").addEventListener("input", () => updateWordCount("hum-input", "hum-in-wc"));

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
      if (e.dataTransfer.files && e.dataTransfer.files[0]) setSelectedFile(e.dataTransfer.files[0]);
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
    $("hum-run-btn").addEventListener("click", runHumanizer);

    $("send-to-humanize-btn").addEventListener("click", () => {
      if (!state.currentReport) return;
      const rep = state.currentReport;
      const fullText = rep.text || "";
      const aiSents = (rep.ai_detection?.sentences || []).filter((s) => s.label !== "human");
      if (fullText.length <= 8000 || !aiSents.length) {
        $("hum-input").value = fullText;
      } else {
        $("hum-input").value = aiSents
          .map((s) => fullText.slice(s.start, s.end))
          .join("\n\n");
      }
      updateWordCount("hum-input", "hum-in-wc");
      switchView("humanize");
    });

    $("hum-copy-btn").addEventListener("click", async () => {
      const out = $("hum-output").value;
      if (!out) return;
      await navigator.clipboard.writeText(out);
      $("hum-copy-btn").textContent = "Kopyalandı";
      setTimeout(() => { $("hum-copy-btn").textContent = "Kopyala"; }, 1500);
    });

    $("hum-rescan-btn").addEventListener("click", () => {
      const out = $("hum-output").value.trim();
      if (!out) return;
      $("text-input").value = out;
      setSelectedFile(null);
      updateWordCount("text-input", "live-word-count");
      switchView("scan");
    });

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
