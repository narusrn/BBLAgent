"""Read-only monitoring view over agents/memory/runs.jsonl — one JSON data
endpoint plus a single self-contained static HTML page that renders it
client-side (vanilla JS, no build step, no new dependency). Both live under
api/ rather than a separate static-file server since FastAPI already runs
here and this is the only place that needs to read runs.jsonl for display.
"""

import json
import logging
from pathlib import Path

from fastapi import APIRouter, Depends
from fastapi.responses import HTMLResponse

from agents.runner import RUNS_LOG_PATH
from api.routes.chat import require_api_key

logger = logging.getLogger(__name__)
router = APIRouter(tags=["Dashboard"])

MAX_RUNS_RETURNED = 500


@router.get(
    "/api/v1/runs",
    summary="List logged runs (dashboard data)",
    description="Raw agents/memory/runs.jsonl, newest first, capped to the "
    f"last {MAX_RUNS_RETURNED}. Powers /dashboard. Same `X-API-Key` gate as "
    "/chat/completion, since each record holds a real user question/answer.",
)
async def list_runs(api_key: str = Depends(require_api_key)):
    path = Path(RUNS_LOG_PATH)
    if not path.exists():
        return []
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            logger.warning("skipping malformed line in %s", RUNS_LOG_PATH)
    records.reverse()
    return records[:MAX_RUNS_RETURNED]


@router.get("/dashboard", include_in_schema=False)
async def dashboard_page():
    # The page itself is unauthenticated static HTML/JS — it holds no data.
    # It asks for the token client-side and sends it as X-API-Key on the
    # /api/v1/runs fetch, same pattern as streamlit_app.py's gate.
    return HTMLResponse(_DASHBOARD_HTML)


_DASHBOARD_HTML = """\
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>BBL Assistant — Runs Dashboard</title>
<style>
  :root { color-scheme: light dark; }
  body { font-family: system-ui, sans-serif; margin: 0; padding: 2rem; max-width: 1100px; margin-inline: auto; }
  h1 { font-size: 1.3rem; margin-bottom: 0.25rem; }
  .sub { color: #888; font-size: 0.85rem; margin-bottom: 1.5rem; }
  #login { display: flex; gap: 0.5rem; align-items: center; margin-top: 3rem; justify-content: center; }
  #login input { padding: 0.5rem; font-size: 1rem; width: 260px; }
  #login button { padding: 0.5rem 1rem; font-size: 1rem; cursor: pointer; }
  #login-error { color: #d33; font-size: 0.85rem; }
  #app { display: none; }
  .stats { display: grid; grid-template-columns: repeat(4, 1fr); gap: 1rem; margin-bottom: 1.5rem; }
  .card { border: 1px solid #8884; border-radius: 8px; padding: 1rem; text-align: center; }
  .card .value { font-size: 1.6rem; font-weight: 600; }
  .card .label { font-size: 0.8rem; color: #888; }
  canvas { width: 100%; height: 140px; border: 1px solid #8884; border-radius: 8px; margin-bottom: 1.5rem; }
  table { width: 100%; border-collapse: collapse; font-size: 0.85rem; }
  th, td { text-align: left; padding: 0.4rem 0.6rem; border-bottom: 1px solid #8883; }
  tr[data-row]:hover { background: #8881; cursor: pointer; }
  pre { white-space: pre-wrap; word-break: break-word; background: #8881; padding: 0.75rem; border-radius: 6px; }
  #refresh { float: right; cursor: pointer; }
</style>
</head>
<body>

<div id="login">
  <input id="token-input" type="password" placeholder="Access token (X-API-Key)">
  <button id="connect">Connect</button>
  <span id="login-error"></span>
</div>

<div id="app">
  <h1>BBL Assistant — Runs Dashboard <span id="refresh" title="Reload">🔄</span></h1>
  <div class="sub">Live view over agents/memory/runs.jsonl — last <span id="count">0</span> runs</div>

  <div class="stats">
    <div class="card"><div class="value" id="stat-total">-</div><div class="label">Total runs</div></div>
    <div class="card"><div class="value" id="stat-success">-</div><div class="label">Success rate</div></div>
    <div class="card"><div class="value" id="stat-latency">-</div><div class="label">Avg latency</div></div>
    <div class="card"><div class="value" id="stat-tokens">-</div><div class="label">Avg tokens</div></div>
  </div>

  <canvas id="chart" width="1000" height="140"></canvas>

  <table>
    <thead><tr><th>Time</th><th>Session</th><th>Question</th><th>Latency</th><th>Tokens</th><th>OK</th></tr></thead>
    <tbody id="runs-body"></tbody>
  </table>
</div>

<script>
const TOKEN_KEY = "bbl_dashboard_token";

function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
}

async function fetchRuns(token) {
  const res = await fetch("/api/v1/runs", { headers: { "X-API-Key": token } });
  if (!res.ok) throw new Error("unauthorized");
  return res.json();
}

function showLogin(message) {
  document.getElementById("login").style.display = "flex";
  document.getElementById("app").style.display = "none";
  document.getElementById("login-error").textContent = message || "";
}

function showApp(data) {
  document.getElementById("login").style.display = "none";
  document.getElementById("app").style.display = "block";
  render(data);
}

function render(data) {
  const total = data.length;
  const completed = data.filter(d => d.completed).length;
  const latencies = data.map(d => (d.usage && d.usage.latency) || 0);
  const tokens = data.map(d => (d.usage && d.usage.total_tokens) || 0);
  const avg = arr => arr.length ? arr.reduce((a, b) => a + b, 0) / arr.length : 0;

  document.getElementById("count").textContent = total;
  document.getElementById("stat-total").textContent = total;
  document.getElementById("stat-success").textContent = total ? (100 * completed / total).toFixed(1) + "%" : "-";
  document.getElementById("stat-latency").textContent = avg(latencies).toFixed(2) + "s";
  document.getElementById("stat-tokens").textContent = Math.round(avg(tokens));

  drawChart([...latencies].reverse()); // oldest -> newest, left to right
  renderTable(data);
}

function drawChart(points) {
  const canvas = document.getElementById("chart");
  const ctx = canvas.getContext("2d");
  const w = canvas.width, h = canvas.height, pad = 10;
  ctx.clearRect(0, 0, w, h);
  if (!points.length) return;
  const max = Math.max(...points, 1);
  const stepX = points.length > 1 ? (w - 2 * pad) / (points.length - 1) : 0;
  const y = p => h - pad - (p / max) * (h - 2 * pad);

  ctx.strokeStyle = "#4f7cff";
  ctx.lineWidth = 2;
  ctx.beginPath();
  points.forEach((p, i) => {
    const x = pad + i * stepX;
    i === 0 ? ctx.moveTo(x, y(p)) : ctx.lineTo(x, y(p));
  });
  ctx.stroke();

  ctx.fillStyle = "#4f7cff";
  points.forEach((p, i) => {
    const x = pad + i * stepX;
    ctx.beginPath();
    ctx.arc(x, y(p), 3, 0, 2 * Math.PI);
    ctx.fill();
  });
}

function renderTable(data) {
  const tbody = document.getElementById("runs-body");
  tbody.innerHTML = "";
  data.forEach(d => {
    const row = document.createElement("tr");
    row.dataset.row = "1";
    const latency = d.usage && d.usage.latency != null ? d.usage.latency.toFixed(2) + "s" : "-";
    const totalTokens = d.usage && d.usage.total_tokens != null ? d.usage.total_tokens : "-";
    row.innerHTML = `<td>${escapeHtml(d.created_at || "")}</td>` +
      `<td>${escapeHtml(d.session_id || "")}</td>` +
      `<td>${escapeHtml((d.question || "").slice(0, 60))}</td>` +
      `<td>${latency}</td><td>${totalTokens}</td><td>${d.completed ? "✅" : "❌"}</td>`;

    const detail = document.createElement("tr");
    const cell = document.createElement("td");
    cell.colSpan = 6;
    cell.innerHTML = `<pre>${escapeHtml(JSON.stringify(d, null, 2))}</pre>`;
    detail.appendChild(cell);
    detail.style.display = "none";

    row.addEventListener("click", () => {
      detail.style.display = detail.style.display === "none" ? "table-row" : "none";
    });
    tbody.appendChild(row);
    tbody.appendChild(detail);
  });
}

document.getElementById("connect").addEventListener("click", async () => {
  const token = document.getElementById("token-input").value;
  try {
    const data = await fetchRuns(token);
    sessionStorage.setItem(TOKEN_KEY, token);
    showApp(data);
  } catch (e) {
    showLogin("Invalid token");
  }
});

document.getElementById("refresh").addEventListener("click", async () => {
  const token = sessionStorage.getItem(TOKEN_KEY);
  if (!token) return;
  try {
    render(await fetchRuns(token));
  } catch (e) {
    sessionStorage.removeItem(TOKEN_KEY);
    showLogin("Session expired — reconnect");
  }
});

(async function boot() {
  const token = sessionStorage.getItem(TOKEN_KEY);
  if (!token) return showLogin();
  try {
    showApp(await fetchRuns(token));
  } catch (e) {
    sessionStorage.removeItem(TOKEN_KEY);
    showLogin();
  }
})();
</script>
</body>
</html>
"""
