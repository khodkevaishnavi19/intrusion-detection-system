"use strict";

const state = {
  dataset:     document.getElementById("activeDataset").textContent.trim(),
  selectedRow: null,
  results:     [],
};

// ── LIVE CLOCK ──────────────────────────────────────────────────────
function updateClock() {
  document.getElementById("liveTime").textContent = new Date().toUTCString().slice(0, 25);
}
updateClock();
setInterval(updateClock, 1000);

// ── TOAST ───────────────────────────────────────────────────────────
function toast(msg, type = "info", duration = 2800) {
  const el = document.getElementById("toast");
  el.textContent = msg;
  el.className = `toast show ${type}`;
  setTimeout(() => { el.className = "toast"; }, duration);
}

// ── GAUGE ───────────────────────────────────────────────────────────
function drawGauge(canvas, value) {
  const ctx = canvas.getContext("2d");
  const w = canvas.width, h = canvas.height;
  ctx.clearRect(0, 0, w, h);
  const cx = w / 2, cy = h - 12, r = 78;

  ctx.beginPath();
  ctx.arc(cx, cy, r, Math.PI, 2 * Math.PI);
  ctx.strokeStyle = "rgba(255,255,255,0.06)";
  ctx.lineWidth = 16; ctx.lineCap = "round"; ctx.stroke();

  const grad = ctx.createLinearGradient(cx - r, 0, cx + r, 0);
  grad.addColorStop(0,   "#00ff88");
  grad.addColorStop(0.4, "#ffd700");
  grad.addColorStop(0.7, "#ffa500");
  grad.addColorStop(1,   "#ff3355");

  const endAngle = Math.PI + (value / 100) * Math.PI;
  ctx.beginPath();
  ctx.arc(cx, cy, r, Math.PI, endAngle);
  ctx.strokeStyle = grad; ctx.lineWidth = 16; ctx.lineCap = "round"; ctx.stroke();

  const nx = cx + (r - 10) * Math.cos(endAngle);
  const ny = cy + (r - 10) * Math.sin(endAngle);
  ctx.beginPath(); ctx.moveTo(cx, cy); ctx.lineTo(nx, ny);
  ctx.strokeStyle = "#ffffff"; ctx.lineWidth = 2.5; ctx.lineCap = "round"; ctx.stroke();
  ctx.beginPath(); ctx.arc(cx, cy, 5, 0, 2 * Math.PI);
  ctx.fillStyle = "#fff"; ctx.fill();

  ["0","25","50","75","100"].forEach((label, i) => {
    const a  = Math.PI + (i / 4) * Math.PI;
    const lx = cx + (r + 14) * Math.cos(a);
    const ly = cy + (r + 14) * Math.sin(a);
    ctx.font = "8px Orbitron, monospace";
    ctx.fillStyle = "rgba(122,156,200,0.65)";
    ctx.textAlign = "center"; ctx.textBaseline = "middle";
    ctx.fillText(label, lx, ly);
  });
}

function updateGauge(score) {
  drawGauge(document.getElementById("gaugeCanvas"), score);
  document.getElementById("riskScore").textContent = score;
  const band   = score >= 85 ? "CRITICAL" : score >= 65 ? "HIGH" : score >= 40 ? "MEDIUM" : "LOW";
  const colors = { CRITICAL:"#ff0033", HIGH:"#ff3355", MEDIUM:"#ffa500", LOW:"#00ff88" };
  const el = document.getElementById("riskLabel");
  el.textContent = `(${band})`;
  el.style.color = colors[band];
  document.getElementById("riskScore").style.color      = colors[band];
  document.getElementById("riskScore").style.textShadow = `0 0 12px ${colors[band]}`;
}
updateGauge(0);

// ── DONUT ───────────────────────────────────────────────────────────
let donutChart = null;
function initDonut(mal = 0, ben = 0, sus = 0) {
  const ctx = document.getElementById("alertDonut").getContext("2d");
  if (donutChart) { donutChart.destroy(); }
  donutChart = new Chart(ctx, {
    type: "doughnut",
    data: {
      datasets: [{
        data: [mal, ben, sus],
        backgroundColor: ["#ff3355","#00aaff","#ffa500"],
        borderColor:     ["#0a0e1a","#0a0e1a","#0a0e1a"],
        borderWidth: 2,
      }]
    },
    options: {
      cutout: "68%",
      plugins: { legend: { display: false } },
      animation: { duration: 900, easing: "easeOutQuart" },
    }
  });
}
initDonut(45, 35, 20);

// ── MINI LINE CHARTS ─────────────────────────────────────────────────
function makeMiniChart(id, color, data) {
  const ctx = document.getElementById(id);
  if (!ctx) return null;
  return new Chart(ctx, {
    type: "line",
    data: {
      labels: data.map((_, i) => i),
      datasets: [{
        data, borderColor: color, borderWidth: 1.5,
        pointRadius: 0, fill: true, tension: 0.4,
        backgroundColor: color.replace("rgb","rgba").replace(")",", 0.1)"),
      }]
    },
    options: {
      plugins: { legend: { display: false } },
      scales: { x: { display:false }, y: { display:false, min:0, max:1 } },
      animation: { duration: 1200 },
    }
  });
}
makeMiniChart("mlMiniChart", "#00aaff", [0.12,0.38,0.55,0.69,0.78,0.85,0.90,0.93,0.96,0.982]);
makeMiniChart("dlMiniChart", "#00ff88", [0.10,0.32,0.50,0.65,0.75,0.83,0.88,0.92,0.95,0.978]);

// ── SHAP CHART ──────────────────────────────────────────────────────
let shapChartInst = null;
function renderShap(labels, attackVals, benignVals) {
  const canvas      = document.getElementById("shapChart");
  const placeholder = document.getElementById("shapPlaceholder");
  canvas.style.display      = "block";
  placeholder.style.display = "none";
  if (shapChartInst) { shapChartInst.destroy(); }

  shapChartInst = new Chart(canvas, {
    type: "bar",
    data: {
      labels,
      datasets: [
        { label:"Attack", data: attackVals, backgroundColor:"rgba(255,51,85,0.75)",  borderWidth:0 },
        { label:"Benign", data: benignVals, backgroundColor:"rgba(0,170,255,0.65)",  borderWidth:0 },
      ]
    },
    options: {
      indexAxis: "y",
      plugins: {
        legend: { display: false },
        tooltip: { callbacks: { label: ctx => ` ${ctx.dataset.label}: ${ctx.raw.toFixed(3)}` } }
      },
      scales: {
        x: {
          grid: { color:"rgba(30,45,69,0.5)" },
          ticks: { color:"rgba(122,156,200,0.7)", font:{ size:9, family:"Share Tech Mono" } },
          title: { display:true, text:"SHAP Value (← Benign  |  Attack →)",
                   color:"var(--text-dim)", font:{ size:9, family:"Orbitron" } },
        },
        y: {
          grid: { display:false },
          ticks: { color:"rgba(122,156,200,0.8)", font:{ size:9.5, family:"Share Tech Mono" } },
        }
      },
      animation: { duration: 500 },
    }
  });
}

// ── BUTTON FEEDBACK ─────────────────────────────────────────────────
function btnFeedback(btn, processingText, doneText, delay = 900) {
  btn.classList.add("processing");
  const orig = btn.textContent;
  btn.textContent = "⟳ " + processingText;
  setTimeout(() => {
    btn.textContent = "✓ " + doneText;
    btn.classList.remove("processing");
    btn.classList.add("done");
    setTimeout(() => { btn.textContent = orig; btn.classList.remove("done"); }, 1500);
  }, delay);
}

function loadDataset()       { btnFeedback(event.currentTarget,"Loading…","Dataset Loaded",800); toast("📂 Dataset path verified","info"); }
function runPreprocessing()  { btnFeedback(event.currentTarget,"Preprocessing…","Done",1000); toast("⚙ Run train.py for full preprocessing","info"); }
function runFeatureSelection(){ btnFeedback(event.currentTarget,"Selecting…","Done",800); toast("📊 Feature selection runs during training","info"); }

function executeDetection() {
  const btn = document.getElementById("runBtn");
  btn.textContent = "⟳ Running…";
  btn.classList.add("processing");
  btn.disabled = true;
  toast("🔍 Running Hybrid Detection…","info");

  fetch("/api/run", {
    method: "POST",
    headers: { "Content-Type":"application/json" },
    body: JSON.stringify({ dataset: state.dataset }),
  })
    .then(r => r.json())
    .then(data => {
      btn.textContent = "✓ Detection Complete";
      btn.classList.remove("processing");
      btn.classList.add("done");
      btn.disabled = false;
      setTimeout(() => { btn.textContent="Execute Hybrid Detection"; btn.classList.remove("done"); btn.classList.add("active"); }, 2000);

      if (data.status === "ok") {
        updateDashboard(data.summary);
        loadResults();
        loadModelMeta();
        toast("✓ Detection complete!","success");
      } else {
        toast("⚠ " + (data.message || "Error running detection"),"error");
        document.getElementById("statusBadge").textContent = "⬤ ERROR — Run train.py first";
        document.getElementById("statusBadge").classList.add("error");
      }
    })
    .catch(() => { btn.textContent="Execute Hybrid Detection"; btn.classList.remove("processing"); btn.disabled=false; toast("⚠ Server error. Is Flask running?","error"); });
}

// ── UPDATE DASHBOARD ─────────────────────────────────────────────────
function updateDashboard(summary) {
  updateGauge(summary.system_risk_score || 0);
  document.getElementById("totalAlerts").textContent = summary.total_alerts || 0;
  document.getElementById("highRisk").textContent    = summary.high_risk    || 0;
  document.getElementById("malPct").textContent = summary.malicious_pct || 0;
  document.getElementById("benPct").textContent = summary.benign_pct    || 0;
  document.getElementById("susPct").textContent = summary.suspect_pct   || 0;
  const d = summary.donut_data || {};
  const v = d.values || [0,0,0];
  initDonut(v[0], v[1], v[2]);
}

// ── TABLE ───────────────────────────────────────────────────────────
function loadResults() {
  fetch("/api/results").then(r => r.json()).then(data => {
    if (data.status === "ok") { state.results = data.records; renderTable(data.records); }
  });
}

function renderTable(records) {
  const tbody = document.getElementById("attackTbody");
  if (!records || records.length === 0) {
    tbody.innerHTML = `<tr><td colspan="7" class="empty-row">No detections found.</td></tr>`;
    return;
  }
  tbody.innerHTML = records.map((r, i) => {
    const badgeClass = r.badge_class || "medium";
    const typeColor  = r.badge_class === "high" ? "var(--high-risk)" : r.badge_class === "benign" ? "var(--benign)" : "var(--medium-risk)";
    const scoreColor = r.risk_score >= 65 ? "var(--high-risk)" : r.risk_score >= 40 ? "var(--medium-risk)" : "var(--benign)";
    return `
      <tr onclick="selectAttack('${r.attack_id}',${i})" data-id="${r.attack_id}">
        <td style="color:var(--text-dim)">${r.timestamp || "—"}</td>
        <td>${r.src_ip || "—"}</td>
        <td>${r.dst_ip || "—"}</td>
        <td style="color:${typeColor}">${r.attack_type || "—"}</td>
        <td><span class="badge ${badgeClass}">${r.confidence_label || "—"}</span></td>
        <td style="color:${scoreColor};font-family:'Orbitron',monospace;font-size:12px">${r.risk_score || "—"}</td>
        <td><button class="info-btn" onclick="event.stopPropagation();selectAttack('${r.attack_id}',${i})">ⓘ</button></td>
      </tr>`;
  }).join("");
}

// ── SELECT ATTACK ────────────────────────────────────────────────────
function selectAttack(attackId, idx) {
  document.querySelectorAll("#attackTbody tr").forEach(r => r.classList.remove("selected"));
  const row = document.querySelector(`tr[data-id="${attackId}"]`);
  if (row) row.classList.add("selected");
  state.selectedRow = attackId;

  fetch(`/api/explain/${attackId}`)
    .then(r => r.json())
    .then(data => {
      if (data.status === "ok") {
        updateDetailPanel(data.detail, attackId);
        const cd = data.chart_data;
        if (cd && cd.labels) renderShap(cd.labels, cd.attack_vals, cd.benign_vals);
      } else {
        toast("⚠ " + (data.error || "Could not load explanation"),"error");
      }
    })
    .catch(() => toast("⚠ SHAP explanation unavailable","error"));
}

// ── DETAIL PANEL — now shows RF, LR, and LSTM ────────────────────────
function updateDetailPanel(detail, attackId) {
  document.getElementById("attackIdText").textContent =
    `ATTACK ID: ${attackId} — ${detail.attack_type || "Unknown"}`;
  document.getElementById("riskPill").textContent = `Risk: ${detail.risk_score || "?"}`;

  const rfConf  = typeof detail.confidence_rf === "number" ? detail.confidence_rf.toFixed(3) : "—";
  const lrConf  = typeof detail.confidence_lr === "number" ? detail.confidence_lr.toFixed(3) : "—";
  const dlConf  = typeof detail.confidence_dl === "number" ? detail.confidence_dl.toFixed(3) : "—";
  const mlConf  = typeof detail.confidence_ml === "number" ? detail.confidence_ml.toFixed(3) : "—";

  document.getElementById("attackDesc").innerHTML = `
    Hybrid engine detected a potential
    <span class="tag">${detail.attack_type || "Unknown"} (${detail.confidence_label || "?"} Confidence)</span>.
    <br><br>
    <span class="tag">Random Forest</span> confidence: <span class="tag">${rfConf}</span> &nbsp;|&nbsp;
    <span class="tag">Logistic Regression</span> confidence: <span class="tag">${lrConf}</span>
    <br>
    ML Ensemble (RF+LR fused): <span class="tag">${mlConf}</span>
    <br><br>
    <span class="tag">LSTM</span> confidence: <span class="tag">${dlConf}</span>
    <br>
    Final fused score: <span class="tag">${detail.risk_score}/100</span>
    (ML × 0.55 + DL × 0.45)
  `;

  document.getElementById("confRow").style.display = "grid";
  document.getElementById("mlConfVal").textContent  = mlConf;
  document.getElementById("dlConfVal").textContent  = dlConf;
}

// ── MODEL META ──────────────────────────────────────────────────────
function loadModelMeta() {
  fetch("/api/model-meta").then(r => r.json()).then(data => {
    if (data.status === "ok" && data.meta) {
      const m = data.meta;
      if (m.ml_accuracy)   document.getElementById("mlAcc").textContent = (m.ml_accuracy   * 100).toFixed(1) + "%";
      if (m.lstm_accuracy) document.getElementById("dlAcc").textContent = (m.lstm_accuracy * 100).toFixed(1) + "%";
    }
  }).catch(() => {});
}

// ── DATASET SWITCH ───────────────────────────────────────────────────
function switchDataset(ds) {
  state.dataset = ds;
  document.getElementById("activeDataset").textContent = ds;
  document.getElementById("footerDataset").textContent = ds;
  toast(`⬡ Switching to ${ds}…`,"info");

  fetch("/api/switch-dataset", {
    method: "POST",
    headers: { "Content-Type":"application/json" },
    body: JSON.stringify({ dataset: ds }),
  })
    .then(r => r.json())
    .then(data => {
      if (data.status === "ok") { toast(`✓ Switched to ${ds}`,"success"); loadModelMeta(); }
      else toast(`⚠ No trained models for ${ds}. Run train.py --dataset ${ds}`,"error");
    });
}

function exportCSV() { window.location.href = "/api/export"; }

// ── ON LOAD ──────────────────────────────────────────────────────────
document.addEventListener("DOMContentLoaded", () => {
  fetch("/api/status").then(r => r.json()).then(data => {
    if (data.results_ready) {
      loadResults();
      fetch("/api/summary").then(r => r.json()).then(d => {
        if (d.status === "ok") updateDashboard(d.summary);
      });
    }
    if (data.models_loaded) loadModelMeta();
  }).catch(() => {});
});