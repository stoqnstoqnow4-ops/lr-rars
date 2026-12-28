// LR-RARS 前端：检索演示 / 实验结果 / 人工评估 / 系统概况
const $ = (s) => document.querySelector(s);
const api = (p, body) =>
  fetch(p, body ? { method: "POST", headers: { "Content-Type": "application/json" },
                   body: JSON.stringify(body) } : undefined).then((r) => r.json());

// ---------- 标签页 ----------
document.querySelectorAll(".tab").forEach((b) =>
  b.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach((x) => x.classList.remove("active"));
    document.querySelectorAll(".panel").forEach((x) => x.classList.remove("active"));
    b.classList.add("active");
    $("#" + b.dataset.tab).classList.add("active");
    if (b.dataset.tab === "metrics") loadMetrics();
    if (b.dataset.tab === "about") loadAbout();
    if (b.dataset.tab === "annotate") loadAnnotate();
  })
);

// ---------- 检索 ----------
document.querySelectorAll(".ex").forEach((e) =>
  e.addEventListener("click", () => { $("#q").value = e.textContent; runQuery(); })
);
$("#go").addEventListener("click", runQuery);
$("#q").addEventListener("keydown", (e) => { if (e.key === "Enter") runQuery(); });

async function runQuery() {
  const text = $("#q").value.trim();
  if (!text) return;
  $("#go").disabled = true;
  $("#results").innerHTML = '<div class="meta">检索中…</div>';
  const d = await api("/api/query", { text, mode: $("#mode").value, topk: 8 });
  $("#go").disabled = false;
  if (d.error) { $("#results").innerHTML = `<div class="meta">${d.error}</div>`; return; }
  $("#qmeta").innerHTML =
    `查询词：<b>${d.terms.join(" / ") || "（无）"}</b>　` +
    `搜索器：${d.stats.mode}　展开节点：${d.stats.expanded}　` +
    `候选数：${d.stats.n_cand}　未登录词比例：${(d.stats.oov_ratio * 100).toFixed(0)}%`;
  if (!d.results.length) {
    $("#results").innerHTML = '<div class="meta">没有候选结果</div>';
    return;
  }
  $("#results").innerHTML = d.results.map((r, i) => {
    const conf = r.confidence;
    const cls = conf >= 0.5 ? "conf" : conf >= 0.2 ? "" : "low";
    const paths = Object.entries(r.paths || {})
      .map(([c, p]) => `<div class="path"><b>${c}</b> → ${p.join(" → ")}</div>`)
      .join("");
    return `<div class="card">
      <div class="top">
        <div class="ug"><span class="rank">${i + 1}</span>${r.ug}</div>
      </div>
      <div class="zh">参考译文：${r.zh_ref}</div>
      <div style="margin-top:8px">
        <span class="badge ${cls}">置信度 ${(conf * 100).toFixed(1)}%</span>
        <span class="badge">路径 ${r.path.toFixed(3)}</span>
        <span class="badge">BM25 ${r.bm25.toFixed(3)}</span>
        <span class="badge">翻译模型 ${r.tm.toFixed(3)}</span>
        <span class="badge">PRF ${r.prf.toFixed(3)}</span>
        <span class="badge">覆盖率 ${(r.coverage * 100).toFixed(0)}%</span>
        <span class="badge">平均跳数 ${r.hops}</span>
      </div>
      ${paths ? `<div class="paths">证据链：${paths}</div>` : ""}
    </div>`;
  }).join("");
}

// ---------- 实验结果 ----------
let metricsLoaded = false;
async function loadMetrics() {
  if (metricsLoaded) return;
  const m = await api("/api/metrics");
  if (m.error) { $("#metrics-body").textContent = m.error; return; }
  metricsLoaded = true;
  const rows = (obj, cols) => Object.entries(obj).map(([k, v]) =>
    `<tr><td>${k}</td>${cols.map((c) => `<td class="num">${
      typeof v[c] === "number" ? v[c].toFixed(4) : (v[c] ?? "")}</td>`).join("")}</tr>`).join("");
  const head = (cols) => `<tr><th>方法</th>${cols.map((c) =>
    `<th class="num">${c}</th>`).join("")}</tr>`;
  const C = ["R@1", "R@5", "R@10", "R@50", "MRR"];
  let h = `<h3>主结果（测试集 · 自动短语查询）</h3><table>${head(C)}${
    rows(m.main, C)}</table>`;
  h += `<h3>搜索器对比（路径单信号）</h3><table>${head(["R@1", "R@10", "MRR", "avg_expanded"])}${
    Object.entries(m.search).map(([k, v]) => {
      const p = v["路径单信号"];
      return `<tr><td>${k}</td><td class="num">${p["R@1"].toFixed(4)}</td>
        <td class="num">${p["R@10"].toFixed(4)}</td>
        <td class="num">${p["MRR"].toFixed(4)}</td>
        <td class="num">${p.avg_expanded}</td></tr>`;
    }).join("")}</table>`;
  h += `<h3>消融实验</h3><table>${head(C)}${rows(m.ablation, C)}</table>`;
  h += `<h3>置信度校准</h3><table><tr><th>方法</th><th class="num">ECE</th>
    <th class="num">Brier</th><th class="num">AUC</th></tr>${
    ["未校准(线性映射)", "温度缩放", "Platt缩放", "逻辑回归校准"].map((k) => {
      const v = m.calibration[k]; if (!v) return "";
      return `<tr><td>${k}</td><td class="num">${v.ECE.toFixed(4)}</td>
        <td class="num">${v.Brier.toFixed(4)}</td>
        <td class="num">${v.AUC.toFixed(4)}</td></tr>`;
    }).join("")}</table>`;
  $("#metrics-body").innerHTML = h;
}

// ---------- 系统概况 ----------
let aboutLoaded = false;
async function loadAbout() {
  if (aboutLoaded) return;
  const d = await api("/api/info");
  aboutLoaded = true;
  const kv = (o) => `<table><tr><th>项</th><th>值</th></tr>${
    Object.entries(o).map(([k, v]) =>
      `<tr><td>${k}</td><td>${typeof v === "object" ? JSON.stringify(v) : v}</td></tr>`
    ).join("")}</table>`;
  $("#about-body").innerHTML =
    `<h3>数据与索引</h3>${kv({
      "语料句对（维汉）": d["语料句对"],
      "训练/开发/测试": JSON.stringify(d["训练/开发/测试"]),
      "词级对齐词典": d["词级词典"],
      "字级对齐词典": d["字级词典"],
      "反向对齐词典": d["反向词典"],
      "索引词项数": d["索引词项"],
      "共现图词数": d["共现图词数"],
    })}<h3>无监督挖掘出的维吾尔语后缀</h3>
    <p>${d["挖掘后缀"].join("　")}</p>
    <h3>融合方式</h3><p><code>${JSON.stringify(d["融合方式"])}</code></p>`;
}

// ---------- 人工评估 ----------
async function loadAnnotate() {
  const d = await api("/api/annotate");
  $("#ann-progress").textContent = `已标注 ${d.done} / ${d.items.length}`;
  const btn = (field, val, cur) =>
    `<button class="${String(cur) === String(val) ? "sel" : ""}" data-f="${field}" data-v="${val}">${val}</button>`;
  $("#ann-list").innerHTML = d.items.map((it, idx) => `
    <div class="card ann-item ${it.sem ? "done" : ""}" data-qid="${it.qid}" data-idx="${idx}">
      <div class="zh">中文问题：<b>${it["中文问题"]}</b></div>
      <div class="ug">${it["系统输出的维吾尔语句"]}</div>
      <div class="zh">参考译文：${it["参考译文"]}　置信度 ${it["置信度"]}</div>
      <div class="score"><span>语义正确性</span>${[1,2,3,4,5].map((v) => btn("sem", v, it.sem)).join("")}</div>
      <div class="score"><span>翻译流畅度</span>${[1,2,3,4,5].map((v) => btn("flu", v, it.flu)).join("")}</div>
    </div>`).join("");
  $("#ann-list").querySelectorAll(".score button").forEach((b) =>
    b.addEventListener("click", async () => {
      const card = b.closest(".ann-item");
      card.querySelectorAll(`.score button[data-f="${b.dataset.f}"]`)
        .forEach((x) => x.classList.remove("sel"));
      b.classList.add("sel");
      const it = d.items[Number(card.dataset.idx)];
      const sem = card.querySelector('.score button[data-f="sem"].sel');
      const flu = card.querySelector('.score button[data-f="flu"].sel');
      await api("/api/annotate", {
        qid: it.qid,
        "中文问题": it["中文问题"],
        "系统输出的维吾尔语句": it["系统输出的维吾尔语句"],
        "参考译文": it["参考译文"],
        "置信度": it["置信度"],
        "语义正确性(1-5)": sem ? sem.dataset.v : "",
        "翻译流畅度(1-5)": flu ? flu.dataset.v : "",
        "标注人": $("#who").value || "",
      });
      if (sem && flu) card.classList.add("done");
      const st = await api("/api/annotate");
      $("#ann-progress").textContent = `已标注 ${st.done} / ${st.items.length}`;
    }));
}
$("#reload-ann").addEventListener("click", loadAnnotate);

runQuery();
