(() => {
  // ---------------- api helper ----------------
  async function api(url, options = {}) {
    const opts = { ...options };
    opts.headers = { ...(opts.headers || {}) };
    if (opts.json !== undefined) {
      opts.headers["Content-Type"] = "application/json";
      opts.body = JSON.stringify(opts.json);
      delete opts.json;
    }
    const resp = await fetch(url, opts);
    let data = null;
    try { data = await resp.json(); } catch (_) { data = { ok: false, error: "响应解析失败" }; }
    if (!resp.ok) {
      throw new Error(data.error || `请求失败 (${resp.status})`);
    }
    return data;
  }

  // ---------------- toast ----------------
  function toast(message, type = "info", ms = 3200) {
    const wrap = document.getElementById("toast-wrap");
    if (!wrap) return;
    const el = document.createElement("div");
    el.className = `toast ${type}`;
    el.textContent = message;
    wrap.appendChild(el);
    setTimeout(() => {
      el.classList.add("hide");
      setTimeout(() => el.remove(), 300);
    }, ms);
  }

  // ---------------- modal ----------------
  function openModal(id) {
    const m = document.getElementById(id);
    if (m) m.classList.add("open");
  }
  function closeModal(id) {
    const m = document.getElementById(id);
    if (m) m.classList.remove("open");
  }
  function bindModalClosers(modalEl) {
    modalEl.querySelectorAll("[data-close]").forEach((el) => {
      el.addEventListener("click", () => modalEl.classList.remove("open"));
    });
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape" && modalEl.classList.contains("open")) modalEl.classList.remove("open");
    });
  }
  document.querySelectorAll(".modal").forEach(bindModalClosers);

  document.getElementById("btn-settings")?.addEventListener("click", () => {
    loadSettingsModal();
    openModal("settings-modal");
  });

  // ---------------- table helpers ----------------
  function escapeHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function fmtSize(bytes) {
    if (!bytes && bytes !== 0) return "-";
    if (bytes < 1024) return bytes + " B";
    if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + " KB";
    if (bytes < 1024 * 1024 * 1024) return (bytes / 1024 / 1024).toFixed(1) + " MB";
    return (bytes / 1024 / 1024 / 1024).toFixed(2) + " GB";
  }

  function fmtTime(ts) {
    if (!ts) return "-";
    const d = new Date(ts * 1000);
    const p = (n) => String(n).padStart(2, "0");
    return `${d.getFullYear()}-${p(d.getMonth() + 1)}-${p(d.getDate())} ${p(d.getHours())}:${p(d.getMinutes())}`;
  }

  function statusBadge(status) {
    const map = {
      indexed: '<span class="badge ok">已索引</span>',
      processing: '<span class="badge warn">处理中</span>',
      skipped: '<span class="badge info">已跳过</span>',
      failed: '<span class="badge err">失败</span>',
    };
    return map[status] || `<span class="badge">${escapeHtml(status)}</span>`;
  }

  // ---------------- markdown renderer ----------------
  function highlight(text) {
    return escapeHtml(text)
      .replace(/&lt;(\/)?(h[1-6]|p|pre|blockquote|ul|ol|li|table|thead|tbody|tr|th|td|strong|em|code|br )&gt;/gi, "&lt;$1$2&gt;");
  }

  function renderMd(src) {
    const lines = String(src || "").split("\n");
    let html = "";
    let inCode = false;
    let codeBuf = [];
    let listType = null;
    let listBuf = [];

    const flushList = () => {
      if (listBuf.length) {
        const tag = listType === "ol" ? "ol" : "ul";
        html += `<${tag}>${listBuf.join("")}</${tag}>`;
        listBuf = [];
        listType = null;
      }
    };

    const pushBlock = (block) => {
      if (block.trim()) html += `<p>${block.trim()}</p>\n`;
    };

    const inline = (s) => {
      let t = escapeHtml(s);
      t = t.replace(/`([^`]+)`/g, "<code>$1</code>");
      t = t.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
      t = t.replace(/\*([^*]+)\*/g, "<em>$1</em>");
      t = t.replace(/\[([^\]]+)\]\((https?:\/\/[^)\s]+)\)/g, '<a href="$2" target="_blank" rel="noopener">$1</a>');
      return t;
    };

    let para = [];
    for (const rawLine of lines) {
      if (inCode) {
        if (rawLine.trim().startsWith("```")) {
          inCode = false;
          html += `<pre><code>${escapeHtml(codeBuf.join("\n"))}</code></pre>\n`;
          codeBuf = [];
        } else {
          codeBuf.push(rawLine);
        }
        continue;
      }
      if (rawLine.trim().startsWith("```")) {
        flushList();
        pushBlock(para.join(" ")); para = [];
        inCode = true;
        continue;
      }
      const h = rawLine.match(/^(#{1,6})\s+(.+)$/);
      if (h) {
        flushList();
        pushBlock(para.join(" ")); para = [];
        const level = h[1].length;
        html += `<h${level}>${inline(h[2])}</h${level}>\n`;
        continue;
      }
      if (/^\s*>\s?/.test(rawLine)) {
        flushList();
        pushBlock(para.join(" ")); para = [];
        html += `<blockquote>${inline(rawLine.replace(/^\s*>\s?/, ""))}</blockquote>\n`;
        continue;
      }
      const ul = rawLine.match(/^\s*[-*+]\s+(.+)/);
      const ol = rawLine.match(/^\s*\d+[.、)]\s+(.+)/);
      if (ul || ol) {
        pushBlock(para.join(" ")); para = [];
        const tag = ol ? "ol" : "ul";
        if (listType && listType !== tag) flushList();
        listType = tag;
        listBuf.push(`<li>${inline((ul ? ul[1] : ol[1]).trim())}</li>`);
        continue;
      }
      if (rawLine.trim() === "") {
        flushList();
        if (para.length) {
          pushBlock(para.join(" "));
          para = [];
        }
        continue;
      }
      para.push(rawLine.trim());
    }
    flushList();
    pushBlock(para.join(" "));
    return html.trim();
  }

  // ---------------- settings ----------------
  let cachedSettings = null;
  let cachedModels = null;

  async function loadModels(force = false) {
    if (cachedModels && !force) return cachedModels;
    const data = await api("/api/models");
    cachedModels = data;
    return data;
  }

  async function getSettings(force = false) {
    if (cachedSettings && !force) return cachedSettings;
    cachedSettings = await api("/api/settings");
    return cachedSettings;
  }

  function fillSelect(el, items, valueKey, labelKey, allOption) {
    el.innerHTML = "";
    if (allOption) {
      const o = document.createElement("option");
      o.value = "";
      o.textContent = allOption;
      el.appendChild(o);
    }
    for (const it of items || []) {
      const o = document.createElement("option");
      o.value = it[valueKey];
      o.textContent = typeof labelKey === "function" ? labelKey(it) : (it[labelKey] ?? "");
      el.appendChild(o);
    }
  }

  async function loadSettingsModal() {
    const [models, settings] = await Promise.all([loadModels(), getSettings()]);
    fillSelect(document.getElementById("set-chat-model"), models.chat, "name", (m) => `${m.name} (${(m.size/1e9).toFixed(1)}GB)`, "(自动选择最后一个可用模型)");
    fillSelect(document.getElementById("set-embed-model"), models.embed, "name", "name");
    if (models.embed.length && !models.embed.some(m => m.name === settings.embed_model)) {
      settings.embed_model = models.embed[0].name;
    }
    document.getElementById("set-chat-model").value = settings.chat_model || "";
    document.getElementById("set-embed-model").value = settings.embed_model || "";
    const temp = document.getElementById("set-temperature");
    temp.value = settings.temperature;
    document.getElementById("set-temperature-out").textContent = settings.temperature;
    temp.addEventListener("input", () => {
      document.getElementById("set-temperature-out").textContent = temp.value;
    });
    document.getElementById("set-topk").value = settings.top_k;
    document.getElementById("set-chunksize").value = settings.chunk_size;
    document.getElementById("set-overlap").value = settings.overlap;
    document.getElementById("set-system").value = settings.system_prompt;
  }

  document.getElementById("btn-save-settings")?.addEventListener("click", async () => {
    const patch = {
      chat_model: document.getElementById("set-chat-model").value,
      embed_model: document.getElementById("set-embed-model").value,
      temperature: parseFloat(document.getElementById("set-temperature").value),
      top_k: parseInt(document.getElementById("set-topk").value, 10) || 5,
      chunk_size: parseInt(document.getElementById("set-chunksize").value, 10) || 500,
      overlap: parseInt(document.getElementById("set-overlap").value, 10) || 50,
      system_prompt: document.getElementById("set-system").value,
    };
    try {
      cachedSettings = await api("/api/settings", { method: "POST", json: patch });
      toast("设置已保存", "ok");
      closeModal("settings-modal");
    } catch (e) {
      toast(e.message, "err");
    }
  });

  // ---------------- ollama status ----------------
  async function refreshOllamaStatus() {
    const dot = document.getElementById("ollama-dot");
    const text = document.getElementById("ollama-text");
    if (!dot) return;
    try {
      const data = await loadModels();
      dot.className = "dot " + (data.online ? "online" : "offline");
      const active = data.all.filter((m) => m.kind === "chat").length;
      text.textContent = data.online ? `Ollama 在线 · ${active} 个对话模型` : "Ollama 离线";
    } catch (e) {
      dot.className = "dot offline";
      text.textContent = "Ollama 离线";
    }
  }

  // ---------------- highlight in chunk text ----------------
  function highlightText(text, query) {
    if (!query) return escapeHtml(text);
    let re;
    try { re = new RegExp(`(${query.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")})`, "gi"); }
    catch (_) { return escapeHtml(text); }
    return escapeHtml(text).replace(re, "<mark>$1</mark>");
  }

  // ---------------- boot ----------------
  document.addEventListener("DOMContentLoaded", () => {
    document.body.dataset.boot = "called";
    refreshOllamaStatus();
    const page = document.body.dataset.page;
    document.querySelectorAll(`.nav-item[data-nav="${page === 'kb-detail' ? 'kb' : page}"]`).forEach(el => el.classList.add("active"));
    const boot = window.__pageInit;
    document.body.dataset.bootfn = typeof boot;
    if (boot) {
      document.body.dataset.init = "main-boot-called";
      boot().catch((e) => toast(e.message || String(e), "err"));
    }
  });

  window.RAG = {
    api, toast, escapeHtml, fmtSize, fmtTime, statusBadge, renderMd,
    highlightText, openModal, closeModal, loadModels, loadSettingsModal,
    getSettings, refreshOllamaStatus,
  };
})();